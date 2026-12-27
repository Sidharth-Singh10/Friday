"""Linux session policy, kept outside the portable keyword/turn pipeline."""
import asyncio
import subprocess


def unlocked():
    try:
        status = subprocess.check_output(
            ["loginctl","show-session","auto","-p","Active","-p","LockedHint"],
            timeout=2,text=True,stderr=subprocess.DEVNULL)
    except (OSError,subprocess.SubprocessError):
        return False
    return {"Active=yes","LockedHint=no"}.issubset(status.splitlines())


async def supervise(engine,emit):
    paused = False
    while True:
        if not await asyncio.to_thread(unlocked):
            if not paused:
                emit("wake_paused")
            paused = True
            await asyncio.sleep(1)
            continue
        paused = False
        capture = asyncio.create_task(engine.listen())
        try:
            while not (await asyncio.wait([capture],timeout=1))[0]:
                if not await asyncio.to_thread(unlocked):
                    break
            if capture.done():
                await capture
        except (OSError,EOFError,TimeoutError,ValueError,subprocess.SubprocessError) as error:
            emit("wake_retry",message=str(error) or "Microphone disconnected")
            await asyncio.sleep(3)
        finally:
            capture.cancel()
            await asyncio.gather(capture,return_exceptions=True)
            engine.interrupt()
            if engine.response:
                await asyncio.gather(engine.response,return_exceptions=True)
                engine.response = None
