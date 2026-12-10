"""
/v3 handler: PBO with user-authored constraints (design/V3_CONSTRAINTS.md).

- `init` and duel answers work as in /v2, except that a duel answer after a result gets an error.
- `constraints` (any time after `init`): the fits are read into one weight per candidate
  (optim/constraints.py) and the `constraintsAck` carries the brief §3 counts. Then, by phase
  (brief §6):
    warm-up       ack only; the weights apply from the BO phase.
    BO            ack, then a fresh duel chosen under the new weights replaces the pending one.
    after result  ack, then the session reopens with a fresh duel and ends only on `finish`.
- BO duels are chosen among the candidates that meet the marks (optim/PBO.py,
  `_select_next_duel_weighted`).
- `finish` gets the `result` and ends the session.
- Every `duel` carries `best` (brief §5): `null` in warm-up, then the current best layout among the
  fitting candidates (all of them when none fit) and pBest. `result.optimalParameter` uses the same
  rule, so finishing names the layout the last duel showed as best.

Every frame in both directions is printed as a one-line summary and appended in full to a
per-connection JSONL file under $PBO_V3_LOG_DIR (default logs/v3). Each record is stamped with the
session phase at that moment (before-init, warmup, bo, after-result).
"""

import asyncio
import json
import math
import os
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path

import torch
import websockets

from optim.constraints import MIN_W, read_fits
from optim.PBO import PreferentialBOSession
from optim.reporting import sample_surface
from study.recorder import make_recorder

connected_clients = set()

#: Where the per-connection message traces go.
LOG_DIR = Path(os.environ.get("PBO_V3_LOG_DIR", "logs/v3"))

#: pBest (brief §5): posterior draws, seeded as optim.reporting does so the number is reproducible.
BEST_SAMPLES = 256
BEST_SEED = 0
#: Joint sampling needs an N x N Cholesky. Above this many candidates pBest is left out.
MAX_BEST_POINTS = 4096


# ── Current best ─────────────────────────────────────────────────────────────


def current_best(session) -> dict | None:
    """
    Brief §5: the layout `result.optimalParameter` names if the participant finishes now, and how
    sure the model is of it.

    params : posterior-mean argmax over the fitting candidates (w >= MIN_W), or over all of them
             when there are no marks or nothing fits.
    pBest  : share of posterior utility samples, over the same candidates, in which `params` is
             the argmax.

    `sample_surface` seeds its own draws and restores the RNG, so the duel sequence is unaffected.
    """
    model, weights = session.model, session.weights
    if model is None:
        return None
    idx = torch.arange(session.N)
    if weights is not None and bool((weights >= MIN_W).any()):
        idx = (weights >= MIN_W).nonzero().squeeze(-1)
    X = session.all_X[idx]
    if len(X) > MAX_BEST_POINTS:
        with torch.no_grad():
            mean = model.posterior(X).mean.squeeze(-1)
        return {"params": session.configs[int(idx[int(mean.argmax())])], "pBest": None}
    F, mean, _ = sample_surface(model, X, n_samples=BEST_SAMPLES, seed=BEST_SEED)
    k = int(mean.argmax())
    p_best = float((F.argmax(dim=-1) == k).double().mean())
    return {"params": session.configs[int(idx[k])], "pBest": round(p_best, 3)}


# ── Formatting ───────────────────────────────────────────────────────────────


def _short(duel_id) -> str:
    return str(duel_id)[:8] if duel_id else "-"


def _params(p) -> str:
    if not isinstance(p, dict):
        return str(p)
    return "{" + ", ".join(f"{k}={v}" for k, v in p.items()) + "}"


def summarise(msg: dict) -> str:
    """One-line description of a frame, in either direction."""
    kind = msg.get("type", "duel")  # duel answers may omit "type", as in /v2
    if kind == "init":
        space = msg.get("parameters")
        if isinstance(space, str):
            try:
                space = json.loads(space)
            except ValueError:
                space = None
        if isinstance(space, dict) and all(isinstance(v, list) for v in space.values()):
            sizes = " x ".join(f"{k}({len(v)})" for k, v in space.items())
            desc = f"{sizes} = {math.prod(len(v) for v in space.values())} candidates"
        else:
            desc = "parameters unreadable"
        return f"init n_init={msg.get('n_init')} n_bo={msg.get('n_bo')} {desc}"
    if kind == "duel" and "choice" in msg:
        return f"duel answer {_short(msg.get('duelId'))} choice={msg.get('choice')}"
    if kind == "duel":
        prog = msg.get("progress") or {}
        best = msg.get("best")
        if "best" not in msg:
            best_text = ""
        elif best is None:
            best_text = " best=null"
        else:
            best_text = f" best={_params(best.get('params'))} pBest={best.get('pBest')}"
        return (
            f"duel {_short(msg.get('duelId'))} {msg.get('phase')} "
            f"{prog.get('current')}/{prog.get('total')} "
            f"A={_params(msg.get('optionA'))} B={_params(msg.get('optionB'))}{best_text}"
        )
    if kind == "constraints":
        cset = msg.get("set") if isinstance(msg.get("set"), dict) else {}
        fits = msg.get("fits") if isinstance(msg.get("fits"), dict) else {}
        set_ids = [c.get("id") for c in cset.get("constraints") or [] if isinstance(c, dict)]
        return (
            f"constraints set.version={cset.get('version')} set ids={set_ids} "
            f"fits.params={fits.get('params')} rows={len(fits.get('rows') or [])}"
        )
    if kind == "constraintsAck":
        return (
            f"constraintsAck version={msg.get('version')} fitting={msg.get('fitting')}/"
            f"{msg.get('candidates')} effective={msg.get('effective')} "
            f"missing={msg.get('missing')} unmatched={msg.get('unmatched')}"
        )
    if kind == "finish":
        return "finish"
    if kind == "result":
        return (
            f"result optimalParameter={_params(msg.get('optimalParameter'))} "
            f"comparisons={msg.get('totalComparison')}"
        )
    if kind == "error":
        return f"error: {msg.get('message')}"
    if kind == "connected":
        return f"connected: {msg.get('message')}"
    return f"{kind} (unrecognised type)"


def _state_text(state: dict) -> str:
    if state["phase"] == "before-init":
        return "phase=before-init"
    pending = ",".join(_short(d) for d in state["pending"]) or "-"
    return f"phase={state['phase']} duels={state['duelsDone']} pending={pending}"


# ── Trace ────────────────────────────────────────────────────────────────────


class ConnectionTrace:
    """Prints one line per frame and appends the full frame to this connection's JSONL file.

    Never raises: losing the trace must not take down a session.
    """

    def __init__(self, websocket) -> None:
        self.conn = uuid.uuid4().hex[:6]
        self._t0 = time.perf_counter()
        self._last_in = None
        self._warned = False
        self.file = None
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            self.file = LOG_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{self.conn}.jsonl"
        except OSError as exc:
            self._say("!!", f"could not create {LOG_DIR} ({exc}); printing only")
        self.event("open", peer=str(getattr(websocket, "remote_address", None)), log=str(self.file))

    def _say(self, arrow: str, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"{stamp} [v3 {self.conn}] {arrow} {text}", flush=True)

    def _write(self, record: dict) -> None:
        if self.file is None:
            return
        record = {
            "at": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "t": round(time.perf_counter() - self._t0, 3),
            "conn": self.conn,
            **record,
        }
        try:
            with open(self.file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            if not self._warned:
                self._warned = True
                self._say("!!", f"trace write failed ({exc}); printing only")

    def inbound(self, raw, msg: dict, state: dict) -> None:
        self._last_in = time.perf_counter()
        self._say("<-", f"{summarise(msg)}  | {_state_text(state)}")
        self._write({"dir": "in", "size": len(raw), "state": state, "msg": msg})

    def bad_frame(self, raw, exc: Exception, state: dict) -> None:
        self._say("!!", f"frame is not JSON ({exc}): {str(raw)[:200]!r}")
        self._write({"dir": "in", "size": len(raw), "state": state, "error": str(exc),
                     "raw": str(raw)[:5000]})

    def outbound(self, msg: dict, state: dict, extra: dict | None = None) -> None:
        ms = None
        if self._last_in is not None:
            ms = round((time.perf_counter() - self._last_in) * 1e3, 1)
        after = "" if ms is None else f"  ({ms:.0f} ms after the last message in)"
        more = "" if not extra else " " + " ".join(f"{k}={v}" for k, v in extra.items())
        self._say("->", f"{summarise(msg)}{more}{after}")
        self._write({"dir": "out", "ms": ms, "state": state, "msg": msg, **(extra or {})})

    def note(self, text: str, **fields) -> None:
        self._say("..", text)
        self._write({"dir": "note", "text": text, **fields})

    def event(self, kind: str, **fields) -> None:
        self._say("**", f"{kind} " + " ".join(f"{k}={v}" for k, v in fields.items()))
        self._write({"dir": "event", "event": kind, **fields})


def session_state(session, finished: bool) -> dict:
    """Phase and pending duels at this moment. Read-only look at the session's internals."""
    if session is None:
        return {"phase": "before-init"}
    return {
        "phase": "after-result" if finished else session._phase,
        "duelsDone": session._duels_done,
        "pending": [] if finished else list(session._pending),
    }


def duel_weights(session, msg: dict) -> dict | None:
    """Trace only: the marks' weight of the two layouts in an outgoing duel."""
    pair = session._pending.get(msg.get("duelId")) if session is not None else None
    if session is None or session.weights is None or pair is None:
        return None
    a, b = pair
    return {"wA": round(float(session.weights[a]), 3), "wB": round(float(session.weights[b]), 3)}


def check_constraints(msg: dict, trace: ConnectionTrace) -> None:
    """Log-only check from brief §3: the set's ids should match `fits.constraints`."""
    cset, fits = msg.get("set"), msg.get("fits")
    if not isinstance(cset, dict):
        trace.note("WARNING: constraints message has no 'set' object")
        return
    ids = (fits.get("constraints") or []) if isinstance(fits, dict) else []
    set_ids = [c.get("id") for c in cset.get("constraints") or [] if isinstance(c, dict)]
    if set_ids != list(ids):
        trace.note(f"WARNING: set ids {set_ids} differ from fits.constraints {ids} "
                   "(brief §3: warn only, the fits still count)")


# ── Handler ──────────────────────────────────────────────────────────────────


async def handle_client(websocket):
    connected_clients.add(websocket)
    session = None  # per-connection state
    recorder = None
    last_result = None  # the result once one has gone out; None while the session is running
    trace = ConnectionTrace(websocket)
    loop = asyncio.get_running_loop()

    def state() -> dict:
        return session_state(session, last_result is not None)

    async def send(msg: dict) -> None:
        """Send one message, adding what /v3 attaches to duels and results."""
        nonlocal last_result
        if msg.get("type") == "duel" and session is not None:
            # Brief §5: every duel after warm-up carries the current best; null in warm-up.
            if session._phase == "warmup":
                msg["best"] = None
            else:
                msg["best"] = await loop.run_in_executor(None, current_best, session)
        if msg.get("type") == "result" and last_result is None:
            # Brief §5: optimalParameter is the current best, by the same rule and masking.
            if session is not None and session.model is not None:
                best = await loop.run_in_executor(None, current_best, session)
                msg["optimalParameter"] = best["params"]
            last_result = msg
        await websocket.send(json.dumps(msg))
        trace.outbound(msg, state(), duel_weights(session, msg))

    await send({"type": "connected", "message": "PBO Backend v3"})

    try:
        async for raw in websocket:
            try:
                data = json.loads(raw)  # parse once, here
            except json.JSONDecodeError as exc:
                trace.bad_frame(raw, exc, state())
                raise  # same outcome as /v2: the connection ends
            trace.inbound(raw, data, state())
            msg_type = data.get("type", "duel")
            responses = []

            if msg_type == "constraints":
                phase = state()["phase"]
                check_constraints(data, trace)
                if session is None:
                    responses = [{"type": "error",
                                  "message": "send 'init' before 'constraints'"}]
                else:
                    try:
                        weights, counts = read_fits(data, session.configs)
                    except ValueError as exc:
                        # Unreadable fits: keep the previous weights and say why.
                        responses = [{"type": "error",
                                      "message": f"constraints not applied: {exc}"}]
                    else:
                        session.weights = weights
                        cset = data.get("set") if isinstance(data.get("set"), dict) else {}
                        responses = [{"type": "constraintsAck", "version": cset.get("version"),
                                      **counts}]
                        if weights is not None and counts["fitting"] == 0:
                            trace.note("nothing fits: duels use the closest layouts (w >= 0.9 max w),"
                                       " best uses all candidates (brief §4, §5)")
                        # Brief §6: in BO the pending duel is replaced; after a result the session
                        # reopens. In warm-up the ack is all.
                        if phase == "bo":
                            responses.append(
                                await loop.run_in_executor(None, session.replace_pending_duel)
                            )
                        elif phase == "after-result":
                            last_result = None
                            responses.append(await loop.run_in_executor(None, session.reopen))
            elif msg_type == "finish":
                if session is None:
                    responses = [{"type": "error", "message": "send 'init' before 'finish'"}]
                elif last_result is not None:
                    responses = [last_result]  # already finished: send the same result again
                else:
                    # The same result the session builds when the duel cap is reached. Run off the
                    # event loop: it refits the model and samples the posterior.
                    responses = [await loop.run_in_executor(None, session._make_result)]
            elif msg_type == "init":
                n_init = data.get("n_init", 10)
                n_iterations = data.get("n_bo", 12)
                # Study metadata is optional: {"study": {"participant": "P01", ...}} or
                # a flat "participantId". Sessions are recorded either way (an unlabelled
                # session is still analysable); set PBO_DISABLE_SESSION_LOG=1 to opt out.
                recorder = make_recorder(
                    data.get("study") or {"participantId": data.get("participantId")}
                )
                in_paper_folder = (
                    recorder is not None
                    and recorder.dir.parent.resolve() == Path("sessions").resolve()
                )
                if in_paper_folder:
                    trace.note("WARNING: this session is recorded in ./sessions with the paper's "
                               "participants; set PBO_SESSION_LOG_DIR or "
                               "PBO_DISABLE_SESSION_LOG=1")
                session = PreferentialBOSession(
                    json.loads(data["parameters"]),
                    n_init=n_init,
                    n_iterations=n_iterations,
                    warmup="sobol",
                    recorder=recorder,
                    # Study options, both session-level and both off by default:
                    #   randomiseSides — shuffle A/B so a side bias can't masquerade as a
                    #                    preference for the incumbent (always option B otherwise).
                    #   catchEvery     — re-present an earlier pair, sides swapped, every N scored
                    #                    comparisons. Measurement only: never enters the model and
                    #                    never consumes budget, but does cost the participant time.
                    randomise_sides=bool(data.get("randomiseSides", False)),
                    catch_every=int(data.get("catchEvery", 0) or 0),
                )
                last_result = None
                responses = [await session.start_async()]
            elif msg_type == "duel":
                if session is None:
                    responses = [{"type": "error", "message": "send 'init' before 'duel'"}]
                elif last_result is not None:
                    # After `finish` the session's last duel is still pending; don't let an answer
                    # to it restart the duels.
                    responses = [{"type": "error",
                                  "message": "session finished: duel answers are no longer "
                                             "accepted"}]
                else:
                    try:
                        # "client" carries optional interface telemetry (decision time, viewpoint
                        # switches, playback events...). Recorded verbatim; never used by the
                        # optimiser.
                        responses = [await session.submit_preference_async(
                            data["duelId"], data["choice"], data.get("client")
                        )]
                    except (ValueError, RuntimeError) as exc:
                        if recorder is not None:
                            recorder.note("client_error", message=str(exc))
                        responses = [{"type": "error", "message": str(exc)}]
            else:
                responses = [{"type": "error", "message": f"unknown type: {msg_type!r}"}]

            for response in responses:
                await send(response)

    except websockets.exceptions.ConnectionClosed:
        # An abandoned session is study data too: record why it ended before finalising.
        if recorder is not None:
            recorder.close("disconnected")
    except Exception as exc:
        trace.event("crashed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        trace.event(
            "closed",
            code=getattr(websocket, "close_code", None),
            reason=getattr(websocket, "close_reason", None),
            **state(),
        )
        if recorder is not None:
            recorder.close("closed")
        connected_clients.discard(websocket)
