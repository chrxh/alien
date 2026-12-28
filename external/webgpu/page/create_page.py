"""Inserts the logo, the font and the version into the page of ALIEN: create_page.py <template> <output>

The page shows the loading screen of ALIEN before the program has been loaded. The images and the font are part of the page because
they would appear too late as separate files.
"""
import base64
import pathlib
import re
import sys
import zlib

REPOSITORY = pathlib.Path(__file__).parents[3]


# Counterpart of stb_decompress in ImGui
def decompress_font(header):
    words = re.findall(r"0x[0-9a-f]{8}", header.read_text(encoding="utf-8"))
    data = b"".join(int(word, 16).to_bytes(4, "little") for word in words)
    size = int.from_bytes(data[8:12], "big")
    font = bytearray()

    def number(position, length):
        return int.from_bytes(data[position : position + length], "big")

    def copy_data(position, length):
        font.extend(data[position : position + length])
        return position + length

    def repeat(distance, length):
        for _ in range(length):
            font.append(font[-distance])

    position = 16
    while len(font) < size:
        code = data[position]
        if code >= 0x80:
            repeat(number(position + 1, 1) + 1, code - 0x80 + 1)
            position += 2
        elif code >= 0x40:
            repeat(number(position, 2) - 0x4000 + 1, number(position + 2, 1) + 1)
            position += 3
        elif code >= 0x20:
            position = copy_data(position + 1, code - 0x20 + 1)
        elif code >= 0x18:
            repeat(number(position, 3) - 0x180000 + 1, number(position + 3, 1) + 1)
            position += 4
        elif code >= 0x10:
            repeat(number(position, 3) - 0x100000 + 1, number(position + 3, 2) + 1)
            position += 5
        elif code >= 0x08:
            position = copy_data(position + 2, number(position, 2) - 0x0800 + 1)
        elif code == 0x07:
            position = copy_data(position + 3, number(position + 1, 2) + 1)
        elif code == 0x06:
            repeat(number(position + 1, 3) + 1, number(position + 4, 1) + 1)
            position += 5
        elif code == 0x04:
            repeat(number(position + 1, 3) + 1, number(position + 4, 2) + 1)
            position += 6
        else:
            raise ValueError(f"{header} contains the unknown code {code}")
    if len(font) != size or zlib.adler32(font) != number(position + 2, 4):
        raise ValueError(f"{header} is damaged")
    return bytes(font)


def create_url(media_type, content):
    return f"data:{media_type};base64,{base64.b64encode(content).decode()}"


images = REPOSITORY / "resources/images"
values = {
    "LOGO_CORE": create_url("image/png", (images / "logoCore.png").read_bytes()),
    "LOGO_GLOW": create_url("image/png", (images / "logoGlow.png").read_bytes()),
    "REEF_FONT": create_url("font/ttf", decompress_font(REPOSITORY / "external/Fonts/Reef.h")),
    "VERSION": re.search(r'ProgramVersion = "([^"]+)"', (REPOSITORY / "source/Base/Resources.cpp").read_text(encoding="utf-8"))[1],
}
page = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
for name, value in values.items():
    page = page.replace("{{{ " + name + " }}}", value)
pathlib.Path(sys.argv[2]).write_text(page, encoding="utf-8", newline="\n")
