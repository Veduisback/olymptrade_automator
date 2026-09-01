from playwright.sync_api import sync_playwright


URL = "https://olymptrade.com/platform"


with sync_playwright() as p:

    browser = p.chromium.launch_persistent_context(
        "./browser_profile",
        headless=False,
    )

    page = (
        browser.pages[0]
        if browser.pages
        else browser.new_page()
    )

    page.goto(
        URL,
        wait_until="domcontentloaded",
    )

    page.wait_for_timeout(5000)

    for name, selector in [
        ("UP", '[data-trans="deals_upper"]'),
        ("DOWN", '[data-trans="deals_lower"]'),
    ]:

        element = page.locator(selector).first

        print()
        print("=" * 70)
        print(name)
        print("=" * 70)

        print("Count:", element.count())
        print("Text:", element.inner_text())

        result = element.evaluate("""
            (element) => {
                const result = [];

                let current = element;

                for (let level = 0; level < 7 && current; level++) {
                    result.push({
                        level: level,
                        tag: current.tagName,
                        className: current.className,
                        id: current.id,
                        role: current.getAttribute("role"),
                        type: current.getAttribute("type"),
                        dataTrans: current.getAttribute("data-trans"),
                        ariaLabel: current.getAttribute("aria-label"),
                        clickable:
                            typeof current.onclick === "function",
                        html: current.outerHTML.substring(0, 2000)
                    });

                    current = current.parentElement;
                }

                return result;
            }
        """)

        for item in result:

            print()
            print(f"LEVEL {item['level']}")
            print("-" * 50)

            print("TAG:        ", item["tag"])
            print("CLASS:      ", item["className"])
            print("ID:         ", item["id"])
            print("ROLE:       ", item["role"])
            print("TYPE:       ", item["type"])
            print("DATA-TRANS: ", item["dataTrans"])
            print("ARIA:       ", item["ariaLabel"])
            print("ONCLICK:    ", item["clickable"])

            print("HTML:")
            print(item["html"])

    input("\nPress ENTER to close...")

    browser.close()