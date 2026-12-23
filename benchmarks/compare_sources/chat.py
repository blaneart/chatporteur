"""Chat prompts for the comparison text set. The replies are written by the reference model (compare_texts.py replies)."""

# Id, reasoning effort (None: answer straight away), prompt. Replies stop at 500 tokens, so those with reasoning are mostly
# reasoning.
CHATS = [
    ("chat-freezer", "high", "My chest freezer was off for about 20 hours because of a power cut. It was nearly full and I didn't open it. What can I keep?"),
    ("chat-lune", "high", "Pourquoi voit-on toujours la même face de la Lune depuis la Terre ? Explique-le à un enfant de dix ans."),
    ("chat-sets", "high", "In a survey of 60 people, 34 drink tea, 29 drink coffee and 11 drink neither. How many drink both? Then tell me how many drink exactly one."),
    ("chat-debounce", None, "Write a debounce function in TypeScript with a cancel method, and explain when I'd want throttle instead."),
    ("chat-toast", None, "Write a two-minute toast for my brother's wedding. He is a very cautious man who once took a spirit level to a picnic."),
    ("chat-schedule", "high", "Four talks A, B, C and D need slots at 9, 10, 11 and 12. A must be before C. B can't be first or last. D must be right after B. What orders are possible?"),
    ("chat-lettre", None, "Rédige un message court et poli à mon voisin dont le chien aboie toute la journée quand il est au travail."),
    ("chat-lease", None, "Should I lease or buy an electric car if I drive about 8,000 km a year and like to keep cars for a long time?"),
    ("chat-regex", "high", "I need a regular expression that matches 24-hour times such as 07:45 or 23:59 but not 24:00 or 7:5. Show how it works piece by piece."),
    ("chat-sourdough", None, "My sourdough loaf is dense with a gummy line at the bottom. What went wrong?"),
    ("chat-sql-index", "high", "A PostgreSQL query filters on customer_id and sorts by created_at descending with LIMIT 20. It's slow on 50 million rows. What index do I need and why?"),
    ("chat-history", None, "Why did medieval European towns build walls, and why did most of them pull the walls down later?"),
]

# Asked after a long document. The reply is scored; it has to use facts from far back in the context.
LONG_CHATS = [
    ("long-chat-design", "low", ["docs/DESIGN.md", "docs/SERVER.md"], "Using only the two documents above, explain how the program keeps memory use under control, and which of its caches live in memory and which on disk. Mention specific numbers."),
    ("long-chat-code", "low", ["swift/Sources/ChatporteurCore/Cache/LFRUExpertCache.swift"], "Review this file. What does it do, how does it choose what to evict, and which parts would you test first?"),
]
