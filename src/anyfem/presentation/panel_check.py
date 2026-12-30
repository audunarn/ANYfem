"""The picture of a panel buckling check: the elements of each panel in the colour of its highest usage factor."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace

__all__ = ["REFUSED", "BANDS", "panel_check_scene", "with_legend"]

#: Up to this usage factor, its text and its colour.  The last one fails.
BANDS = ((.5, "up to 0.5", "#9ad0ae"), (.8, "0.5 to 0.8", "#d3e29a"), (.95, "0.8 to 0.95", "#f7d774"), (1., "0.95 to 1", "#f4a259"),
         (float("inf"), "above 1", "#c0392b"))
REFUSED, NO_PANEL = "#8a8f98", "#dfe3e8"
FAILS_AND_REFUSED = ("above 1, and refused in another load", "#7b241c")
#: One row of 3-node triangles: by whether it is above 1, and whether another load is refused
UNCERTAIN = {(True, True): ("above 1, NOT RELIABLE: 3-node triangles, and refused in another load", "#4a0d3a"),
             (True, False): ("above 1, NOT RELIABLE: 3-node triangles", "#a3195b"),
             (False, True): ("refused, and NOT RELIABLE in the other loads: 3-node triangles", "#6c5b7b"),
             (False, False): ("up to 1, but NOT RELIABLE: 3-node triangles", "#8e44ad")}
LOOKS = (UNCERTAIN[True, True], UNCERTAIN[True, False], UNCERTAIN[False, True], UNCERTAIN[False, False], FAILS_AND_REFUSED, *(band[1:] for band in reversed(BANDS)))


def _look(run, number):
    """(text, colour) of a panel.  One that is refused in some loads and passes in the others is shown as refused."""
    worst, refused = run.worst(number), run.refused(number)
    if worst is not None and worst.uncertain:
        return UNCERTAIN[worst.use > 1, refused is not None]
    if worst is not None and worst.use > 1:
        return BANDS[-1][1:] if refused is None else FAILS_AND_REFUSED
    if refused is not None or worst is None:
        return "refused", REFUSED
    return next((text, colour) for limit, text, colour in BANDS if worst.use <= limit)


def panel_check_scene(scene, run):
    """``scene`` is the mesh of the result (``ui.scene.build_mesh_scene``)."""
    of_element = {element: number for number, own in enumerate(run.elements) for element in own}
    looks = [_look(run, number) for number in range(len(run.results))]
    result, bare = scene.copy(), False
    result.faces = []
    for patch in scene.faces:
        colours = []
        for polygon in range(len(patch.polygons)):
            element = next((int(owner.id) for owner in patch.owners_for_polygon(polygon) if getattr(owner, "kind", None) == "element"), None)
            number = of_element.get(element)
            bare = bare or number is None
            colours.append(NO_PANEL if number is None else looks[number][1])
        result.faces.append(replace(patch, colors=colours))
    counts = Counter(text for text, _colour in looks)
    entries = [(f"{text}: {counts[text]}", colour) for text, colour in LOOKS if counts[text]]
    entries += [(f"refused: {counts['refused']}", REFUSED)] * bool(counts["refused"]) + [("no panel", NO_PANEL)] * bare
    warned = sum(bool(run.warnings(number)) for number in range(len(run.results)))
    more = f"; panels with warnings, see the table: {warned}" * bool(warned)
    result.legend = {"title": f"Panel buckling, usage factor: {run.title}", "entries": entries,
                     "note": (f"Highest of {len(run.loads)} loads: {', '.join(run.loads)}" if len(run.loads) > 1 else run.loads[0]) + more,
                     "short note": (f"Highest of {len(run.loads)} loads" if len(run.loads) > 1 else run.loads[0] if len(run.loads[0]) <= 40 else f"{run.loads[0][:40]}...") + more}
    return result


def with_legend(image, legend):
    """A captured picture with its legend below it.  A saved picture names its method even when the legend of the window is off.

    A picture that is too narrow for the text gets white beside it.
    """
    from textwrap import wrap
    from PIL import Image, ImageDraw, ImageFont
    size, width = max(12, min(image.width, image.height) // 45), max(image.width, 320)
    font, gap = ImageFont.load_default(size), size // 2
    wide = max(10, int((width - 4 * size) / font.getlength("W")))
    missing = [bytes(font.getmask(text)) for text in ("\uffff", "\U0010ffff")]

    def drawn(text):
        """A letter that the font does not have is written as its number: two names never look the same."""
        return "".join("\\\\" if letter == "\\" else letter if letter.isspace() or letter.isascii() or bytes(font.getmask(letter)) not in missing else f"\\u{{{ord(letter):04x}}}" for letter in text)
    lines = [(text, colour if first else None) for entry, colour in ((legend["title"], None), *legend["entries"], (legend["note"], None))
             for first, text in ((index == 0, part) for index, part in enumerate(wrap(drawn(entry), wide)))]
    result = Image.new("RGB", (width, image.height + gap * 2 + len(lines) * (size + gap)), "white")
    result.paste(image, (0, 0))
    draw, down = ImageDraw.Draw(result), image.height + gap
    for text, colour in lines:
        if colour is not None:
            draw.rectangle((gap, down, gap + size, down + size), fill=colour, outline="black")
        draw.text((gap * 2 + size, down), text, fill="black", font=font)
        down += size + gap
    return result
