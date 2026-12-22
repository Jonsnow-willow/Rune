#!/usr/bin/env python3
"""Generate the specialized FP32 Earth descriptor from an exported mobius.txt.

Usage from the repository root:
    python tools/generate_earth_descriptor.py /path/to/earth.txt

Only the fixed descriptor polynomial tables enter the generated header.
The runtime validates these tables before dispatching the specialized path.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import struct


def read_table(tokens: list[str], key: str, shape: tuple[int, ...]) -> list[float]:
    start = tokens.index(key)
    rank = int(tokens[start + 1])
    actual = tuple(int(x) for x in tokens[start + 2:start + 2 + rank])
    if actual != shape:
        raise ValueError(f"{key}: expected shape {shape}, got {actual}")
    count = 1
    for size in actual:
        count *= size
    start += 2 + rank
    return list(map(float, tokens[start:start + count]))


def rows(values: list[float], width: int) -> list[list[float]]:
    return [values[i:i + width] for i in range(0, len(values), width)]


def fp32_literal(value: float) -> str:
    rounded = struct.unpack("f", struct.pack("f", value))[0]
    text = format(rounded, ".9g")
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def monomial(coefficient: float, powers: list[int]) -> str:
    factors = [
        coordinate + (str(exponent) if exponent > 1 else "")
        for coordinate, exponent in zip("xyz", powers)
        if exponent
    ]
    return "*".join([fp32_literal(coefficient), *factors])


def polynomial(terms: list[tuple[float, list[int]]]) -> str:
    return " + ".join(monomial(coefficient, powers) for coefficient, powers in terms) or "0.0f"


def generate(model_path: Path) -> str:
    tokens = model_path.read_text().split()
    tables = {
        key: read_table(tokens, key, shape)
        for key, shape in [
            ("desc.basis_terms", (45, 5)),
            ("desc.basis_offsets", (25,)),
            ("desc.invariant_terms", (122, 7)),
            ("desc.invariant_offsets", (11,)),
        ]
    }
    basis = rows(tables["desc.basis_terms"], 5)
    invariants = rows(tables["desc.invariant_terms"], 7)

    derivative_terms = [[] for _ in range(24)]
    for output, coefficient, degree, *indices in invariants:
        factors = [int(x) for x in indices[:int(degree)]]
        for position, component in enumerate(factors):
            derivative_terms[component].append(
                (int(output), coefficient, factors[:position] + factors[position + 1:])
            )

    lines: list[str] = []
    emit = lines.append
    emit("""// Included by descriptor.cu inside its anonymous namespace (FP32 only).
// Fixed-degree NEP angular polynomials and invariants for Earth. Coefficients
// and component ordering match the exported polynomial tables. Dispatch is
// enabled only when the model's FP32 tables exactly match these constants.
// Each derivative is the algebraic derivative of its corresponding value.""")
    emit("template<int component,bool gradients>")
    emit("__device__ __forceinline__ void earth_angular_fixed(const Real* unit,Real& value,Real* derivative) {")
    emit("  const Real x=unit[0],y=unit[1],z=unit[2];")
    emit("  const Real x2=x*x,y2=y*y,z2=z*z;")
    emit("  const Real x3=x2*x,y3=y2*y,z3=z2*z;")
    emit("  const Real x4=x2*x2,y4=y2*y2,z4=z2*z2;")
    for component in range(24):
        terms = [
            (coefficient, list(map(int, powers)))
            for index, coefficient, *powers in basis
            if int(index) == component
        ]
        clause = "if" if component == 0 else "else if"
        emit(f"  {clause} constexpr (component=={component}) {{")
        emit("    value=" + polynomial(terms) + ";")
        emit("    if constexpr (gradients) {")
        for axis in range(3):
            derivative = []
            for coefficient, powers in terms:
                if powers[axis]:
                    reduced = powers.copy()
                    reduced[axis] -= 1
                    derivative.append((coefficient * powers[axis], reduced))
            emit(f"      derivative[{axis}]=" + polynomial(derivative) + ";")
        emit("    }")
        emit("  }")
    emit("}")
    emit("template<bool gradients>")
    emit("__device__ __forceinline__ void earth_angular_component(int component,const Real* unit,Real& value,Real* derivative) {")
    emit("  switch (component) {")
    for component in range(24):
        emit(f"    case {component}: earth_angular_fixed<{component},gradients>(unit,value,derivative); break;")
    emit("  }")
    emit("}")
    emit("")
    emit("__device__ __forceinline__ Real earth_invariant(int output,const Real* row) {")
    emit("  Real value=0.0f;")
    emit("  switch (output) {")
    for output in range(10):
        emit(f"  case {output}:")
        for index, coefficient, degree, *indices in invariants:
            if int(index) != output:
                continue
            factors = "*".join(f"row[{int(x)}]" for x in indices[:int(degree)])
            emit(f"    value+={fp32_literal(coefficient)}*{factors};")
        emit("    break;")
    emit("  }")
    emit("  return value;")
    emit("}")
    emit("")
    emit("__device__ __forceinline__ Real earth_moment_gradient(int component,const Real* row,const Real* dq) {")
    emit("  Real value=0.0f;")
    emit("  switch (component) {")
    for component, terms in enumerate(derivative_terms):
        emit(f"  case {component}:")
        for output, coefficient, indices in terms:
            factors = "".join(f"*row[{x}]" for x in indices)
            emit(f"    value+={fp32_literal(coefficient)}*dq[{output*9}]{factors};")
        emit("    break;")
    emit("  }")
    emit("  return value;")
    emit("}")
    emit("")
    emit("""// Compare exact FP32 model tables before using the compiled formulas.
template<size_t n>
bool earth_table_matches(const Tensor& tensor,const Real (&expected)[n]) {
  if (tensor.size()!=n) return false;
  std::vector<Real> actual(n);
  cuda_check(cudaMemcpy(actual.data(),tensor.data(),n*sizeof(Real),cudaMemcpyDeviceToHost));
  return std::equal(actual.begin(),actual.end(),expected);
}
bool earth_polynomials_match(const Model& model) {""")
    for key, values in tables.items():
        variable = key.removeprefix("desc.")
        emit("  static constexpr Real " + variable + "[] = {")
        for index in range(0, len(values), 10):
            emit("    " + ", ".join(fp32_literal(v) for v in values[index:index + 10]) + ",")
        emit("  };")
    emit("""  return earth_table_matches(model.t("desc.basis_terms"),basis_terms) &&
         earth_table_matches(model.t("desc.basis_offsets"),basis_offsets) &&
         earth_table_matches(model.t("desc.invariant_terms"),invariant_terms) &&
         earth_table_matches(model.t("desc.invariant_offsets"),invariant_offsets);
}

bool earth_descriptor_enabled(const Model& model) {
  return model.tensors.count("desc.earth_native_specialized")!=0;
}""")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parents[1] / "rune/potential/src/earth_descriptor.cuh",
    )
    args = parser.parse_args()
    args.output.write_text(generate(args.model))


if __name__ == "__main__":
    main()
