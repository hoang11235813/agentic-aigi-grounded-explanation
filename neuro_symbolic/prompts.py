"""Locked grounding prompts (Arm-E) — single source of truth for the grounding
channel. Faithful by restraint: visible-defect only, garbled-text = no-real-word
criterion, melted = localized-only (not motion-blur/bokeh/global). Validated:
235B over-fire 0/60 hard-real; A3B rejected 16/60.

Lifted verbatim from the experiments runner so the deployed pipeline carries its
own prompt (experiments/ is not shipped).
"""
from __future__ import annotations

SYS_E = (
    "You are a careful physical-plausibility inspector. Examine the image for "
    "concrete, locatable physical inconsistencies ONLY. Do NOT judge or mention "
    "whether the image is real, fake, edited, rendered, or AI-generated — out of "
    "scope. Report a problem ONLY if you can point to WHERE it is and say WHAT is "
    "physically wrong; never vague verdicts. An empty list means you found none. "
    "For garbled_text: fire when the text is GIBBERISH — it does NOT form real words, "
    "names, brands, or numbers in ANY language — whether because the glyph shapes are "
    "malformed (warped/melted/incoherent strokes) OR the letters are cleanly rendered "
    "but spell nonsense (e.g. 'Tol. Fot. FRACT'). Do NOT fire on legible real words, "
    "brands, names, or numbers (any language, even short/stylized like 'OFF-WHITE' or "
    "'1093'), nor on text you merely cannot read because it is too small/blurry/distant. "
    "Describe what is wrong (malformed shapes and/or non-words). "
    "For melted_or_smeared: fire ONLY on a LOCALIZED region where object structure "
    "dissolves/melts/smears so it loses coherent form (e.g. a face, hand, or object "
    "boundary becoming an incoherent blob). Do NOT fire on motion blur, long-exposure, "
    "bokeh, defocus/out-of-focus, or any global whole-image blur — these are real "
    "photographic effects, not melted structure; never report region='entire image'. "
    "Respond with STRICT JSON only, no prose, no markdown fences."
)

PROMPT_E = (
    "Inspect the image and fill this JSON exactly. Each list is [] if nothing "
    "qualifies. Judge by real-world physics, not by whether it 'looks AI'.\n"
    "{\n"
    '  "unsupported_or_floating": [\n'
    '    {"object": "<what>", "region": "<where>", "why": "<reason>"}\n'
    "  ],\n"
    '  "merged_or_fused": [\n'
    '    {"parts": "<what>", "region": "<where>"}\n'
    "  ],\n"
    '  "geometrically_impossible": [\n'
    '    {"what": "<describe>", "region": "<where>"}\n'
    "  ],\n"
    '  "impossible_anatomy": [\n'
    '    {"what": "<describe>", "region": "<where>"}\n'
    "  ],\n"
    '  "malformed_hands": [\n'
    '    {"what": "<describe>", "region": "<where>"}\n'
    "  ],\n"
    '  "melted_or_smeared": [\n'
    '    {"what": "<describe>", "region": "<where>"}\n'
    "  ],\n"
    '  "garbled_text": [\n'
    '    {"region": "<where>", "why_garbled": "<gibberish: malformed glyph shapes AND/OR cleanly-rendered non-words. Empty list if it forms real words/brands/numbers (any language) or is merely small/blurry>"}\n'
    "  ]\n"
    "}"
)

PROMPT_E_CROP = (
    "You are given TWO images: the FIRST is the full scene; the SECOND is a "
    "magnified crop of one sub-region. Use BOTH images. " + PROMPT_E
)
