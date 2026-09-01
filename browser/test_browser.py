from playwright.sync_api import sync_playwright
import json
import re
import time
from collections import deque

PLATFORM_URL = "https://olymptrade.com/platform"
PROFILE_DIR = "./browser_profile"
MONITOR_SECONDS = 60


def extract_events(payload):
    try:
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8", errors="replace")

        data = json.loads(payload)

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            return [data]

    except Exception:
        return []

    return []


def extract_price(title):
    match = re.search(r"[▲▼]\s*([0-9]+\.[0-9]+)", title)

    if match:
        return match.group(1)

    return None


def main():

    with sync_playwright() as p:

        context = p.chromium.launch_persistent_context(
            user_data_dir=PROFILE_DIR,
            headless=False,
        )

        page = context.pages[0] if context.pages else context.new_page()

        start = time.perf_counter()

        websocket_count = 0
        total_frames = 0
        price_changes = 0

        last_price = None

        # Keep a rolling buffer of recent WebSocket events.
        recent_events = deque(maxlen=30)

        # ---------------------------------------------------------
        # WebSocket monitoring
        # ---------------------------------------------------------

        def on_websocket(ws):

            nonlocal websocket_count

            websocket_count += 1
            ws_id = websocket_count

            print(f"\n[WS #{ws_id}] {ws.url[:300]}")

            def on_frame(payload):

                nonlocal total_frames

                total_frames += 1

                timestamp = time.perf_counter() - start

                events = extract_events(payload)

                for event in events:

                    if not isinstance(event, dict):
                        continue

                    event_code = event.get("e")
                    event_type = event.get("t")
                    data = event.get("d")

                    recent_events.append({
                        "time": timestamp,
                        "ws": ws_id,
                        "event": event_code,
                        "type": event_type,
                        "data": data,
                    })

            ws.on("framereceived", on_frame)

        page.on("websocket", on_websocket)

        # ---------------------------------------------------------
        # Open platform
        # ---------------------------------------------------------

        print("\nOpening Olymptrade...")

        page.goto(
            PLATFORM_URL,
            wait_until="domcontentloaded"
        )

        print("URL:", page.url)
        print("TITLE:", page.title())

        print("\n" + "=" * 70)
        print("WEBSOCKET ↔ PRICE TIMELINE")
        print("=" * 70)

        # ---------------------------------------------------------
        # Monitor
        # ---------------------------------------------------------

        last_status = start

        while True:

            now = time.perf_counter()
            elapsed = now - start

            if elapsed >= MONITOR_SECONDS:
                break

            current_title = page.title()
            current_price = extract_price(current_title)

            if (
                current_price is not None
                and current_price != last_price
            ):

                price_changes += 1

                print("\n" + "-" * 70)

                print(
                    f"[PRICE CHANGE #{price_changes}] "
                    f"{current_price} "
                    f"at {elapsed:.3f}s"
                )

                print("-" * 70)

                # Print WebSocket events received immediately
                # before this price change.
                for event in list(recent_events)[-10:]:

                    print(
                        f"{event['time']:8.3f}s | "
                        f"WS#{event['ws']} | "
                        f"e={event['event']} | "
                        f"t={event['type']} | "
                        f"data={str(event['data'])[:300]}"
                    )

                last_price = current_price

            # Periodic status
            if now - last_status >= 10:

                print(
                    f"\n[STATUS] "
                    f"{elapsed:.1f}s | "
                    f"Frames={total_frames} | "
                    f"Prices={price_changes}"
                )

                last_status = now

            page.wait_for_timeout(25)

        # ---------------------------------------------------------
        # Final statistics
        # ---------------------------------------------------------

        elapsed = time.perf_counter() - start

        print("\n\n")
        print("=" * 70)
        print("TIMELINE TEST COMPLETE")
        print("=" * 70)

        print(f"Runtime:        {elapsed:.2f}s")
        print(f"WebSockets:     {websocket_count}")
        print(f"Frames:         {total_frames}")
        print(f"Price changes:  {price_changes}")

        if elapsed:
            print(
                f"Frame rate:     "
                f"{total_frames / elapsed:.2f} frames/sec"
            )

        print("=" * 70)

        input("\nPress Enter to close...")

        context.close()


if __name__ == "__main__":
    main()