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
"""

import asyncio
import json

import torch
import websockets

from optim.constraints import MIN_W, read_fits
from optim.PBO import PreferentialBOSession
from optim.reporting import sample_surface
from study.recorder import make_recorder

connected_clients = set()

#: pBest (brief §5): posterior draws, seeded as optim.reporting does so the number is reproducible.
BEST_SAMPLES = 256
BEST_SEED = 0
#: Joint sampling needs an N x N Cholesky. Above this many candidates pBest is left out.
MAX_BEST_POINTS = 4096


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


async def handle_client(websocket):
    connected_clients.add(websocket)
    session = None  # per-connection state
    recorder = None
    last_result = None  # the result once one has gone out; None while the session is running
    loop = asyncio.get_running_loop()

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
        if msg.get("type") == "result":
            print("One BO Loop Completed, Returning result")
        await websocket.send(json.dumps(msg))

    await websocket.send(json.dumps({"type": "connected", "message": "PBO Backend v3"}))

    try:
        async for raw in websocket:
            data = json.loads(raw)  # parse once, here
            msg_type = data.get("type", "duel")
            responses = []

            if msg_type == "constraints":
                if session is None:
                    responses = [{"type": "error",
                                  "message": "send 'init' before 'constraints'"}]
                else:
                    phase = "after-result" if last_result is not None else session._phase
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
    finally:
        if recorder is not None:
            recorder.close("closed")
        connected_clients.discard(websocket)
