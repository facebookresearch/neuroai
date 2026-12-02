# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import re

# Report layout declarations only; no arbitrary CSS functions or custom properties.
STYLE_PROPERTIES = """
align-items background border border-bottom border-collapse border-left border-radius
border-right border-top color cursor display flex flex-basis flex-direction flex-wrap
font-family font-size font-style font-weight gap height justify-content line-height margin
margin-bottom margin-left margin-right margin-top max-height max-width min-height min-width
opacity overflow overflow-x overflow-y padding padding-bottom padding-left padding-right
padding-top text-align text-decoration user-select vertical-align white-space width
""".split()
_STYLE_TOKEN = (
    r"(?:#[0-9a-fA-F]{3,8}|-?(?:[0-9]*\.)?[0-9]+(?:%|ch|em|rem|px|vh|vw)?|"
    r"[a-zA-Z][a-zA-Z-]*|var\(--color-foreground-secondary\))"
)
STYLE_VALUE_PATTERN = rf"{_STYLE_TOKEN}(?:[ ,\t\n\r\f]+{_STYLE_TOKEN})*"
_STYLE_VALUE = re.compile(STYLE_VALUE_PATTERN)


def report_inline_style(text: str) -> str:
    declarations = []
    for declaration in text.split(";"):
        name, _, value = declaration.partition(":")
        name, value = name.strip().lower(), value.strip()
        if name in STYLE_PROPERTIES and _STYLE_VALUE.fullmatch(value):
            declarations.append(f"{name}:{value}")
    return "; ".join(declarations)
