"""Tool-call conversations for the comparison text set, written for this benchmark. Only assistant turns are scored."""


def tool(name, description, required=None, **properties):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(properties) if required is None else required}}}


S = lambda d: {"type": "string", "description": d}
N = lambda d: {"type": "number", "description": d}
I = lambda d: {"type": "integer", "description": d}

WEATHER = tool("get_forecast", "Hourly weather forecast for a place", place=S("Town or city"), date=S("ISO date"))
TRAINS = tool("search_trains", "Find trains between two stations", ["origin", "destination", "date"], origin=S("Station name"),
              destination=S("Station name"), date=S("ISO date"), after=S("Earliest departure, HH:MM"))
BOOK = tool("book_seat", "Reserve one seat on a train", train_id=S("Id from search_trains"), seat=S("window or aisle"))
READ = tool("read_file", "Read a text file from the workspace", ["path"], path=S("Path relative to the workspace"),
            start_line=I("First line, from 1"), end_line=I("Last line"))
GREP = tool("search_code", "Search the workspace with a regular expression", ["pattern"], pattern=S("Regular expression"),
            glob=S("Only files that match this glob"))
EDIT = tool("replace_in_file", "Replace one exact piece of text in a file", path=S("Path"), old=S("Text to replace"), new=S("New text"))
RUN = tool("run_command", "Run a shell command in the workspace", command=S("Command line"))
SQL = tool("run_query", "Run a read-only SQL query on the shop database (SQLite)", sql=S("One SELECT statement"))
CALENDAR = tool("list_events", "List calendar events in a time range", start=S("ISO date-time"), end=S("ISO date-time"))
CREATE = tool("create_event", "Add an event to the calendar", ["title", "start", "end"], title=S("Title"), start=S("ISO date-time"),
              end=S("ISO date-time"), attendees={"type": "array", "items": {"type": "string"}, "description": "Email addresses"})
CONVERT = tool("convert_currency", "Convert an amount at today's rate", amount=N("Amount"), source=S("ISO code"), target=S("ISO code"))
THERMO = tool("set_thermostat", "Set the target temperature of a room", room=S("Room name"), celsius=N("Target in degrees Celsius"))
SENSORS = tool("read_sensors", "Current temperature and humidity of every room", [])
LIBRARY = tool("find_books", "Search the library catalogue", ["query"], query=S("Title, author or subject"),
               available_only={"type": "boolean", "description": "Leave out books on loan"})
HOLD = tool("place_hold", "Reserve a library book", book_id=S("Id from find_books"), branch=S("Branch to collect it from"))

# Each entry: id, tools, effort, turns. A turn is ("user", text), ("tool", text) or
# ("assistant", reasoning, text, [(name, arguments), ...]).
CONVERSATIONS = [
    ("tool-picnic", [WEATHER], "high", [
        ("user", "We're planning a picnic in Ludlow on 13 June, any time between 11 and 5. When is the best two-hour slot?"),
        ("assistant", "I need the hourly forecast for Ludlow on 13 June, then I can pick the best two hours between 11:00 and 17:00. The year isn't given; the conversation is in 2026, so I'll use 2026-06-13.", "", [("get_forecast", {"place": "Ludlow", "date": "2026-06-13"})]),
        ("tool", '{"place": "Ludlow", "hours": [{"h": 11, "temp": 16, "rain": 0.1, "wind": 14}, {"h": 12, "temp": 17, "rain": 0.0, "wind": 15}, {"h": 13, "temp": 19, "rain": 0.0, "wind": 12}, {"h": 14, "temp": 20, "rain": 0.0, "wind": 9}, {"h": 15, "temp": 20, "rain": 0.0, "wind": 10}, {"h": 16, "temp": 19, "rain": 0.9, "wind": 21}, {"h": 17, "temp": 16, "rain": 2.4, "wind": 26}]}'),
        ("assistant", "Dry from 12 to 15, showers from 16. The warmest and calmest hours are 14 and 15, but the rain starts at 16, so 14:00 to 16:00 ends right when it begins. 13:00 to 15:00 is warm, dry and leaves an hour of margin.", "I'd go for **1 pm to 3 pm**. It should be dry, 19 to 20 °C, with only a light wind.\n\nThe hour after that also looks fine, but rain and stronger wind arrive around 4 pm, so it's worth being packed up by then. Before noon there's a small chance of drizzle and it's a few degrees cooler.", []),
    ]),
    ("tool-train", [TRAINS, BOOK], "high", [
        ("user", "Get me from Leeds to York on 2 March 2026, leaving after 5pm. Window seat, cheapest that arrives before 7."),
        ("assistant", "Search first, then choose the cheapest arriving before 19:00, then book a window seat.", "", [("search_trains", {"origin": "Leeds", "destination": "York", "date": "2026-03-02", "after": "17:00"})]),
        ("tool", '[{"id": "LY1712", "dep": "17:12", "arr": "17:36", "price": 14.90}, {"id": "LY1741", "dep": "17:41", "arr": "18:22", "price": 8.20}, {"id": "LY1808", "dep": "18:08", "arr": "18:33", "price": 11.50}, {"id": "LY1839", "dep": "18:39", "arr": "19:05", "price": 7.60}]'),
        ("assistant", "The cheapest is LY1839 at 7.60, but it arrives at 19:05, which is after 7. Of the rest, LY1741 at 8.20 is the cheapest and arrives at 18:22. The user asked me to get them there with a window seat, so I should book it.", "", [("book_seat", {"train_id": "LY1741", "seat": "window"})]),
        ("tool", '{"status": "confirmed", "reference": "Q7RM2K", "coach": "C", "seat": "14A"}'),
        ("assistant", "", "You're booked on the 17:41 from Leeds, arriving in York at 18:22.\n\n- Price: £8.20\n- Seat: coach C, 14A (window)\n- Reference: Q7RM2K\n\nThere was one cheaper train, the 18:39 at £7.60, but it gets in at 19:05, just after your limit.", []),
    ]),
    ("tool-bugfix", [READ, GREP, EDIT, RUN], "high", [
        ("user", "The test test_pages_last_partial is failing. Can you fix it?"),
        ("assistant", "Find the test first to see what it expects.", "I'll look at the test and the function it calls.", [("search_code", {"pattern": "test_pages_last_partial", "glob": "**/*.py"})]),
        ("tool", "tests/test_paging.py:21:def test_pages_last_partial():"),
        ("assistant", "", "", [("read_file", {"path": "tests/test_paging.py", "start_line": 1, "end_line": 30}), ("search_code", {"pattern": "def page_count", "glob": "**/*.py"})]),
        ("tool", "from shop.paging import page_count\n\n\ndef test_pages_exact():\n    assert page_count(40, 20) == 2\n\n\ndef test_pages_empty():\n    assert page_count(0, 20) == 1\n\n\ndef test_pages_last_partial():\n    assert page_count(41, 20) == 3\n"),
        ("tool", "shop/paging.py:4:def page_count(items, per_page):"),
        ("assistant", "", "", [("read_file", {"path": "shop/paging.py"})]),
        ("tool", '"""Helpers for paged lists."""\n\n\ndef page_count(items, per_page):\n    """Number of pages; an empty list still has one."""\n    return max(1, items // per_page)\n'),
        ("assistant", "The function rounds down, so 41 items at 20 per page gives 2 rather than 3. Round up with integer arithmetic: (items + per_page - 1) // per_page. The empty case still gives max(1, 0) = 1.", "`page_count` rounds down, so a partly filled last page is lost. I'll make it round up.", [("replace_in_file", {"path": "shop/paging.py", "old": "    return max(1, items // per_page)\n", "new": "    return max(1, (items + per_page - 1) // per_page)\n"})]),
        ("tool", "1 replacement made"),
        ("assistant", "", "", [("run_command", {"command": "python -m pytest tests/test_paging.py -q"})]),
        ("tool", "...                                                                      [100%]\n3 passed in 0.02s"),
        ("assistant", "", "Fixed. `page_count` in `shop/paging.py` used floor division, so 41 items at 20 per page came out as 2 pages and the last item had nowhere to go. It now rounds up:\n\n```python\nreturn max(1, (items + per_page - 1) // per_page)\n```\n\nAll three tests in `tests/test_paging.py` pass, including the one for an empty list.", []),
    ]),
    ("tool-sales-sql", [SQL], "high", [
        ("user", "Which three products brought in the most money last quarter (Q3 2025)? Tables: orders(id, placed_on, status), order_lines(order_id, product_id, qty, unit_price), products(id, name)."),
        ("assistant", "Revenue is qty times unit_price, summed per product, for orders placed between 2025-07-01 and 2025-09-30. There's a status column, so cancelled orders may need to be left out. Let me check which values it has before I write the main query.", "", [("run_query", {"sql": "SELECT status, COUNT(*) AS n FROM orders WHERE placed_on >= '2025-07-01' AND placed_on < '2025-10-01' GROUP BY status"})]),
        ("tool", "status | n\npaid | 1184\nrefunded | 37\ncancelled | 62"),
        ("assistant", "Only paid orders brought in money.", "", [("run_query", {"sql": "SELECT p.name, SUM(l.qty * l.unit_price) AS revenue, SUM(l.qty) AS units FROM order_lines l JOIN orders o ON o.id = l.order_id JOIN products p ON p.id = l.product_id WHERE o.status = 'paid' AND o.placed_on >= '2025-07-01' AND o.placed_on < '2025-10-01' GROUP BY p.id, p.name ORDER BY revenue DESC LIMIT 3"})]),
        ("tool", "name | revenue | units\nCanvas tent 4p | 48230.00 | 182\nTrail stove | 21945.50 | 399\nDown quilt | 20160.00 | 96"),
        ("assistant", "", "The top three products in Q3 2025, by revenue:\n\n| Product | Revenue | Units |\n| --- | ---: | ---: |\n| Canvas tent 4p | 48,230.00 | 182 |\n| Trail stove | 21,945.50 | 399 |\n| Down quilt | 20,160.00 | 96 |\n\nI counted paid orders only and left out 37 refunded and 62 cancelled ones. The tent earned more than the other two together.", []),
    ]),
    ("tool-meeting", [CALENDAR, CREATE], "low", [
        ("user", "Find me 45 minutes with priya@example.com on Thursday 9 April 2026, in the afternoon, and book it. Call it Budget review."),
        ("assistant", "", "", [("list_events", {"start": "2026-04-09T12:00:00", "end": "2026-04-09T18:00:00"})]),
        ("tool", '[{"title": "Lunch", "start": "2026-04-09T12:30:00", "end": "2026-04-09T13:30:00"}, {"title": "Hiring sync", "start": "2026-04-09T14:00:00", "end": "2026-04-09T15:00:00"}, {"title": "Dentist", "start": "2026-04-09T16:00:00", "end": "2026-04-09T17:00:00"}]'),
        ("assistant", "", "", [("create_event", {"title": "Budget review", "start": "2026-04-09T15:00:00", "end": "2026-04-09T15:45:00", "attendees": ["priya@example.com"]})]),
        ("tool", '{"id": "evt_5521", "status": "created", "invites_sent": 1}'),
        ("assistant", "", "Done. **Budget review** is in your calendar for Thursday 9 April, 15:00 to 15:45, and Priya has been invited.\n\nIt sits between your hiring sync, which ends at 15:00, and the dentist at 16:00. I can only see your calendar, so Priya may still suggest another time.", []),
    ]),
    ("tool-devises", [CONVERT], "low", [
        ("user", "J'ai trois factures : 480 dollars américains, 12 500 yens et 220 livres sterling. Combien cela fait-il en euros au total ?"),
        ("assistant", "", "", [("convert_currency", {"amount": 480, "source": "USD", "target": "EUR"}), ("convert_currency", {"amount": 12500, "source": "JPY", "target": "EUR"}), ("convert_currency", {"amount": 220, "source": "GBP", "target": "EUR"})]),
        ("tool", '{"amount": 412.80, "currency": "EUR"}'),
        ("tool", '{"amount": 70.00, "currency": "EUR"}'),
        ("tool", '{"amount": 253.00, "currency": "EUR"}'),
        ("assistant", "", "Au total, vos trois factures représentent **735,80 €** au cours du jour :\n\n- 480 $ : 412,80 €\n- 12 500 ¥ : 70,00 €\n- 220 £ : 253,00 €\n\nVotre banque peut appliquer un taux un peu différent et des frais de change ; le montant réellement débité sera sans doute légèrement supérieur.", []),
    ]),
    ("tool-heating", [SENSORS, THERMO], "high", [
        ("user", "The baby's room feels chilly. Make it 19 and turn down anything that's warmer than 21 to 20."),
        ("assistant", "I need the current readings to know which rooms are above 21.", "", [("read_sensors", {})]),
        ("tool", '{"nursery": {"celsius": 17.2, "humidity": 48}, "living room": {"celsius": 22.4, "humidity": 41}, "kitchen": {"celsius": 21.0, "humidity": 52}, "bedroom": {"celsius": 18.6, "humidity": 45}, "study": {"celsius": 23.1, "humidity": 38}}'),
        ("assistant", "The nursery is the baby's room: 17.2, so set it to 19. Warmer than 21: living room (22.4) and study (23.1). The kitchen is exactly 21.0, which isn't warmer than 21, so leave it alone.", "", [("set_thermostat", {"room": "nursery", "celsius": 19}), ("set_thermostat", {"room": "living room", "celsius": 20}), ("set_thermostat", {"room": "study", "celsius": 20})]),
        ("tool", '{"ok": true}'),
        ("tool", '{"ok": true}'),
        ("tool", '{"ok": false, "error": "device offline"}'),
        ("assistant", "The study failed. Report that plainly.", "The nursery is set to 19 °C (it was 17.2 °C) and the living room to 20 °C (it was 22.4 °C).\n\nThe study didn't change: its thermostat is offline. It's the warmest room, at 23.1 °C, so you may want to turn it down by hand or check its batteries.\n\nI left the kitchen alone, since it's at exactly 21 °C.", []),
    ]),
    ("tool-library", [LIBRARY, HOLD], "high", [
        ("user", "Is there anything on beekeeping for beginners I could pick up from the Eastgate branch? Reserve the most recent one."),
        ("assistant", "Search the catalogue for beginner beekeeping books that are available.", "", [("find_books", {"query": "beekeeping for beginners", "available_only": True})]),
        ("tool", '[{"id": "b-2210", "title": "The First Hive", "author": "C. Arden", "year": 2019, "branches": ["Eastgate", "Central"]}, {"id": "b-3047", "title": "A Year with Bees", "author": "L. Osei", "year": 2023, "branches": ["Central"]}, {"id": "b-1175", "title": "Practical Beekeeping", "author": "H. Munro", "year": 2008, "branches": ["Eastgate"]}]'),
        ("assistant", "The most recent is \"A Year with Bees\" (2023), but it's at Central. place_hold takes a branch to collect from, so a hold may move it to Eastgate. The user wants to pick up from Eastgate and wants the most recent one. A hold with branch Eastgate meets both.", "", [("place_hold", {"book_id": "b-3047", "branch": "Eastgate"})]),
        ("tool", '{"status": "in transit", "ready_on": "2026-02-19", "expires_on": "2026-02-26"}'),
        ("assistant", "", "I've reserved **A Year with Bees** by L. Osei (2023), the most recent of the three I found.\n\nIt's at the Central branch now and will be ready to collect from Eastgate on 19 February. They'll keep it for you until the 26th.\n\nIf you'd rather have something today, *The First Hive* by C. Arden (2019) is on the shelf at Eastgate.", []),
    ]),
    ("tool-log-disk", [RUN, READ], "high", [
        ("user", "The build server says the disk is full. What's using the space? Don't delete anything yet."),
        ("assistant", "Look at overall usage first, then the largest directories. Read-only commands only.", "", [("run_command", {"command": "df -h / && du -xh --max-depth=2 /var /home 2>/dev/null | sort -rh | head -n 12"})]),
        ("tool", "Filesystem      Size  Used Avail Use% Mounted on\n/dev/sda1       118G  117G  412M 100% /\n86G\t/var\n71G\t/var/lib\n21G\t/home\n20G\t/home/ci\n12G\t/var/log\n2.1G\t/var/cache"),
        ("assistant", "71 GB in /var/lib. On a build server that is probably Docker. Check.", "", [("run_command", {"command": "du -xh --max-depth=1 /var/lib | sort -rh | head -n 4; docker system df"})]),
        ("tool", "71G\t/var/lib\n68G\t/var/lib/docker\n1.4G\t/var/lib/apt\n312M\t/var/lib/dpkg\nTYPE            TOTAL     ACTIVE    SIZE      RECLAIMABLE\nImages          143       6         49.2GB    44.8GB (91%)\nContainers      9         2         1.1GB     1.0GB (90%)\nLocal Volumes   4         3         2.3GB     210MB (9%)\nBuild Cache     611       0         15.7GB    15.7GB"),
        ("assistant", "", "Docker is using most of it: 68 GB of the 117 GB in use.\n\n- **Old images:** 49.2 GB in 143 images, of which only 6 are in use. About 44.8 GB could be freed.\n- **Build cache:** 15.7 GB, none of it in use.\n- **Logs:** 12 GB in `/var/log`, which is a lot and worth a separate look.\n- **`/home/ci`:** 20 GB, probably old workspaces.\n\nI haven't deleted anything. The safest first step is `docker builder prune`, which removes only the build cache and makes the next few builds slower. `docker image prune -a` would free the most, but it also removes images you might want to roll back to. Shall I run the first one?", []),
    ]),
    ("tool-refactor-name", [GREP, READ, EDIT], "low", [
        ("user", "Rename the function fetchUser to loadUser everywhere in src."),
        ("assistant", "", "", [("search_code", {"pattern": "\\bfetchUser\\b", "glob": "src/**"})]),
        ("tool", "src/api/user.ts:8:export async function fetchUser(id: string): Promise<User> {\nsrc/pages/profile.tsx:3:import { fetchUser } from \"../api/user\";\nsrc/pages/profile.tsx:17:    fetchUser(id).then(setUser).catch(setError);"),
        ("assistant", "", "", [("replace_in_file", {"path": "src/api/user.ts", "old": "export async function fetchUser(id: string)", "new": "export async function loadUser(id: string)"}), ("replace_in_file", {"path": "src/pages/profile.tsx", "old": "import { fetchUser } from \"../api/user\";", "new": "import { loadUser } from \"../api/user\";"}), ("replace_in_file", {"path": "src/pages/profile.tsx", "old": "    fetchUser(id).then(setUser)", "new": "    loadUser(id).then(setUser)"})]),
        ("tool", "1 replacement made"),
        ("tool", "1 replacement made"),
        ("tool", "1 replacement made"),
        ("assistant", "", "", [("search_code", {"pattern": "fetchUser", "glob": "**/*"})]),
        ("tool", "docs/api.md:42:Call `fetchUser(id)` to get a user."),
        ("assistant", "", "`fetchUser` is now `loadUser` everywhere in `src`: the definition in `src/api/user.ts`, and the import and the call in `src/pages/profile.tsx`.\n\nOne mention is left outside `src`, on line 42 of `docs/api.md`. You asked for `src` only, so I didn't touch it. Do you want me to update it too?", []),
    ]),
]
