#!/usr/bin/env python3
"""Compile the CBE library, real gradient plus a forward-mode product.

The real objects are i-PI 3.3.1 ``ch52008.f`` and ``utility.f`` with
``cbe_batch.f90``. The product compiles that potential on dual numbers, so
``H v`` is the directional derivative of the analytic gradient. There is no
finite-difference step.
"""

import re
import subprocess
import sys
from pathlib import Path


def rename_idents(names, text):
    for name in sorted(names, key=len, reverse=True):
        text = re.sub(rf"\b{name}\b", "z" + name.lower(), text, flags=re.I)
    return text


def literals(text):
    pattern = re.compile(r"([+-])?((?:\d+\.\d*|\.\d+)[dD][+-]?\d+)")
    parts = []
    last = 0
    for match in pattern.finditer(text):
        sign, number = match.group(1), match.group(2)
        parts.append(text[last : match.start()])
        if sign:
            parts.append(sign)
        parts.append(f"({number},0d0)")
        last = match.end()
    parts.append(text[last:])
    text = "".join(parts)
    text = re.sub(r"([,/])\s*-\(([^,\n]+),0d0\)", r"\1(-\2,0d0)", text)
    text = re.sub(r"([,/])\s*\+\(([^,\n]+),0d0\)", r"\1(+\2,0d0)", text)
    return text


def real_parts(text):
    def wrap(match):
        return f"real({match.group(1)}).{match.group(2)}.real({match.group(3)})"

    return re.sub(
        r"(\w+(?:\([^()\n]*\))?)\s*\.(lt|gt|le|ge)\.\s*(\([^()\n]*\)|\w+(?:\([^()\n]*\))?)",
        wrap,
        text,
        flags=re.I,
    )


def to_dual(text):
    """Turn the complex-step source into a dual-number source.

    ``implicit complex*16`` becomes a dual implicit type, and each complex
    literal becomes a dual value with a zero derivative. ``real`` is the
    value part, supplied by ``dual_mod``.
    """
    text = re.sub(
        r"(?im)^([ \t]*)implicit\s+complex\*16\s*(\([^)\n]*\))",
        r"\1use dual_mod\n\1implicit type(dual) \2",
        text,
    )
    text = text.replace("complex*16", "type(dual)")
    text = re.sub(r"\(([^,\n()]+),0d0\)", r"dual(\1,0d0,0d0,0d0)", text)
    # A constant expression may not call an overloaded operator. These two
    # vacuum constants are products of defined values, so they are stored
    # as dual numbers with a zero derivative.
    pi = 3.141592653589793
    clight = 2.99792458e8
    cmu = 4.0 * pi * 1.0e-7
    ceps = 1.0 / (cmu * clight * clight)

    def fortran_double(value):
        return f"{value:.16e}".replace("e", "d").replace("E", "d")

    text = re.sub(
        r"PARAMETER\(\s*CMU_0\s*=\s*dual\([^)]*\)\*PI\*dual\([^)]*\)\)",
        f"PARAMETER(     CMU_0 = dual({fortran_double(cmu)},0d0,0d0,0d0))",
        text,
    )
    text = re.sub(
        r"PARAMETER\(CEPSILON_0\s*=\s*dual\([^)]*\)/\(CMU_0\*CLIGHT\*\*2\)\)",
        f"PARAMETER(CEPSILON_0 = dual({fortran_double(ceps)},0d0,0d0,0d0))",
        text,
    )
    def data_literal(match):
        body = match.group(0)
        def wrap(number):
            token = number.group(0)
            if "dual(" in body[max(0, number.start() - 5) : number.start()]:
                return token
            return (
                f"dual({token}d0,0d0,0d0,0d0)"
                if "d" not in token.lower()
                else f"dual({token},0d0,0d0,0d0)"
            )
        return re.sub(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[dD][+-]?\d+)?", wrap, body)
    text = re.sub(r"(?im)^[^\n]*\bDATA\b[^\n]*", data_literal, text)
    return text


def transform(text, idents, commons):
    text = rename_idents(idents, text)
    for name in sorted(commons, key=len, reverse=True):
        text = re.sub(rf"/{name}/", f"/z{name.lower()}/", text, flags=re.I)
    text = re.sub(r"implicit\s+double\s+precision", "implicit complex*16", text, flags=re.I)
    text = re.sub(r"\bdouble\s+precision\b", "complex*16", text, flags=re.I)
    text = literals(text)
    text = real_parts(text)
    text = text.replace("BLOCK DATA PTPACM", "BLOCK DATA zptpacm")
    text = text.replace(
        "if (argd(in(ii)).gt.(0.d0,0d0))",
        "if (real(argd(in(ii))).gt.real((0.d0,0d0)))",
    )
    for name in ("THETA1", "THETA2", "CPHI"):
        text = text.replace(
            f"IF({name}.LT.-(1.0D0,0d0))",
            f"IF(real({name}).LT.real(-(1.0D0,0d0)))",
        )
        text = text.replace(
            f"IF({name}.GT.(1.0D0,0d0))",
            f"IF(real({name}).GT.real((1.0D0,0d0)))",
        )
    return text


def harvest(text):
    subs = set(re.findall(r"(?i)^\s*subroutine\s+([A-Za-z_][\w]*)", text, re.M))
    calls = set(re.findall(r"(?i)\bcall\s+([A-Za-z_][\w]*)", text))
    commons = set(re.findall(r"(?i)common\s*/\s*([A-Za-z_][\w]*)\s*/", text))
    return subs, calls, commons


def run(cmd, cwd):
    completed = subprocess.run(cmd, cwd=cwd, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main():
    # gfortran runs in `work`, so a relative path would start there.
    pot, work, out = (Path(argument).resolve() for argument in sys.argv[1:4])
    work.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    ch = (pot / "ch52008.f").read_text()
    ut = (pot / "utility.f").read_text()
    ch_s, ch_c, ch_k = harvest(ch)
    ut_s, ut_c, ut_k = harvest(ut)
    idents = ch_s | ch_c | ut_s | ut_c
    commons = ch_k | ut_k
    (work / "ch52008_c.f").write_text(to_dual(transform(ch, idents, commons)))
    (work / "utility_c.f").write_text(to_dual(transform(ut, idents, commons)))
    flags = ["-O3", "-fPIC", "-std=legacy", "-ffixed-line-length-none"]
    run(["gfortran", *flags, "-c", str(pot / "ch52008.f"), str(pot / "utility.f")], work)
    run(
        ["gfortran", "-O3", "-fPIC", "-c", str(here / "dual_mod.f90")],
        work,
    )
    run(["gfortran", *flags, "-c", "ch52008_c.f", "utility_c.f"], work)
    run(
        [
            "gfortran",
            *flags,
            "-c",
            str(here / "cbe_batch.f90"),
            str(here / "cbe_hvp.f90"),
        ],
        work,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "gfortran",
            "-O3",
            "-fPIC",
            "-shared",
            "-o",
            str(out),
            "ch52008.o",
            "utility.o",
            "cbe_batch.o",
            "cbe_hvp.o",
            "dual_mod.o",
            "ch52008_c.o",
            "utility_c.o",
        ],
        work,
    )


if __name__ == "__main__":
    main()
