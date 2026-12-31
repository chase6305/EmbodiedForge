"""Font fallback for court and film rendering."""

from functools import lru_cache

from PIL import ImageFont


@lru_cache(maxsize=64)
def _font(size, style):
    faces = {
        "cn": (("NotoSansCJK-Bold.ttc", 2),),
        "bold": (("Ubuntu-B.ttf", 0), ("DejaVuSans-Bold.ttf", 0)),
        "mono": (("DejaVuSansMono-Bold.ttf", 0),),
    }
    for name, index in faces[style]:
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            pass
    if style == "cn":
        return None
    return ImageFont.load_default(size=size)
