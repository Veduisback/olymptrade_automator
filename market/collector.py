
import csv
import json
import time
from datetime import datetime
from pathlib import Path

from playwright.sync_api import sync_playwright


PLATFORM_URL = "https://olymptrade.com/platform"
PROFILE_DIR = "./browser_profile"

PAIR = "ASIA_X"

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def parse_quote(payload):

    try:

        if isinstance(payload, bytes):
            payload = payload.decode(
                "utf-8",
                errors="replace"
            )

        data = json.loads(payload)

        if not isinstance(data, list):
            data = [data]

        for event in data:

            if not isinstance(event, dict):
                continue

            # Live quote event.
            if event.get("e") != 1:
                continue

            data_field = event.get("d")

            if not isinstance(data_field, list):
                continue

            for item in data_field:

                if not isinstance(item, dict):
                    continue

                if item.get("p") != PAIR:
                    continue

                timestamp = item.get("t")
                quote = item.get("q")

                if timestamp is None or quote is None:
                    continue

                return float(timestamp), float(quote)

    except Exception:
        return None

    return None


def main():

    # ---------------------------------------------------------
    # Create a unique CSV for this collection session
    # ---------------------------------------------------------

    session_time = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    csv_path = DATA_DIR / (
        f"{PAIR}_{session_time}.csv"
    )

    csv_file = open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    )

    writer = csv.writer(csv_file)

    writer.writerow([
        "timestamp",
        "price",
        "pair",
    ])

    csv_file.flush()

    quote_count = 0
    last_status = time.perf_counter()

    print()
    print("=" * 70)
    print("OLYMPTRADE MARKET DATA COLLECTOR")
    print("=" * 70)

    print(f"Pair:        {PAIR}")
    print(f"CSV file:    {csv_path}")
    print()
    print("Execution:   DISABLED")
    print("Mode:        DATA COLLECTION ONLY")
    print("=" * 70)

    with sync_playwright() as p:

        context = p.chromium.launch_persistent_context(
            user_data_dir=PROFILE_DIR,
            headless=False,
        )

        page = (
            context.pages[0]
            if context.pages
            else context.new_page()
        )

        def websocket_handler(ws):

            def frame_handler(payload):

                nonlocal quote_count
                nonlocal last_status

                result = parse_quote(payload)

                if result is None:
                    return

                timestamp, price = result

                quote_count += 1

                # -------------------------------------------------
                # Save raw quote
                # -------------------------------------------------

                writer.writerow([
                    f"{timestamp:.3f}",
                    f"{price:.4f}",
                    PAIR,
                ])

                # Make sure data reaches disk continuously.
                csv_file.flush()

                # -------------------------------------------------
                # Terminal output
                # -------------------------------------------------

                print(
                    f"[QUOTE #{quote_count}] "
                    f"t={timestamp:.3f} "
                    f"q={price:.4f}"
                )

                # -------------------------------------------------
                # Status
                # -------------------------------------------------

                now = time.perf_counter()

                if now - last_status >= 10:

                    print(
                        f"\n[STATUS] "
                        f"Quotes collected: {quote_count}"
                    )

                    print(
                        f"[DATA] "
                        f"{csv_path}"
                    )

                    last_status = now

            ws.on(
                "framereceived",
                frame_handler
            )

        page.on(
            "websocket",
            websocket_handler
        )

        print("\nOpening trading platform...")

        page.goto(
            PLATFORM_URL,
            wait_until="domcontentloaded"
        )

        print("\nTITLE:")
        print(page.title())

        print("\nListening for market quotes...")
        print("Press Ctrl+C to stop collection.\n")

        try:

            while True:
                page.wait_for_timeout(100)

        except KeyboardInterrupt:

            print("\n\nStopping collector...")

        finally:

            csv_file.flush()
            csv_file.close()

            context.close()

    print()
    print("=" * 70)
    print("COLLECTION COMPLETE")
    print("=" * 70)

    print(f"Quotes collected: {quote_count}")
    print(f"Dataset saved:    {csv_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
