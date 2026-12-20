"""Key point analysis prompts (kaleido/s1/kpa.py): extraction, matching, residual turn. {platform} in KP_SYS is the video's platform."""
KP_SYS = """You analyse a {platform} comment section. You get numbered comments and summarise WHAT THE COMMENTERS SAY as key points.
A key point is one note of 4-15 words saying what a group of commenters does (joke, ask, praise, criticise, relate, react ...) and about which specific point, moment, person or detail, e.g. "asks why the shop left only one worker on shift" or "jokes that the cat is plotting revenge on the owner". Stay close to the comments' own content and tone: do not upgrade simple reactions into analysis, do not invent points no comment makes.
Key points must be distinct from each other and specific to this comment section (no generic points like "praises the video")."""
KP_USER = """Comments:
{cs}

Write up to {k} key points that together cover as many of these comments as possible; each must be made by at least 2 comments. Return JSON {{"points": ["...", ...]}}. ONLY the JSON."""
MT_SYS = "You match comments to the key point they express. A comment matches a key point if it makes that point (paraphrases and more specific versions count). If none fits, use 0."
MT_USER = """Key points:
{P}

Comments:
{cs}

Return compact JSON on one line: {{"m": {{"<comment number>": <key point number or 0>, ...}}}} with an entry for EVERY comment number. ONLY the JSON."""
# multi-turn residual turn: shown in the same conversation after the model's earlier points
KP_RES = """{n} of these comments match none of the key points you wrote so far:
{cs}

Write up to {k} NEW key points that together cover as many of these unmatched comments as possible; each must be made by at least 2 of them. Do not repeat or reword a key point you already wrote. Return JSON {{"points": ["...", ...]}}. ONLY the JSON."""
