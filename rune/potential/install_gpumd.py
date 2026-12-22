"""Add the optional native Möbius evaluator to a separate GPUMD source copy.

Usage: python -m rune.potential.install_gpumd /path/to/GPUMD-copy
Then configure that copy with ``-DGPUMD_MOBIUS=ON``. This command neither
builds nor replaces an installed GPUMD executable.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil


def _once(text, marker, anchor, replacement):
    if marker in text:
        return text
    if text.count(anchor) != 1:
        raise ValueError(f"Unsupported GPUMD source: expected one {anchor!r}.")
    return text.replace(anchor, replacement, 1)


def _total_virial_hook(root, force, header, run):
    """Add the opt-in run-driver permission for the audited GPUMD interface.

    Older source versions and skeleton test trees keep the full per-atom
    contract. The numerical evaluator never enables this path on its own.
    """
    main_path = root / "src/main_gpumd/main.cu"
    measure_path = root / "src/measure/measure.cuh"
    if not main_path.is_file() or not measure_path.is_file():
        return force, header, run, None
    if not re.search(r'printf\("\* +version 5\.9\.1 +\*\\n"\);',
                     main_path.read_text(encoding="utf-8")):
        return force, header, run, None

    measure = measure_path.read_text(encoding="utf-8")
    start = "  measure.pre_run(number_of_steps, time_step, integrate, group, atom, box, force);"
    step = ("    measure.pre_force(step, time_step, integrate, group, atom, box, force);\n"
            "    compute_force();")
    member = "  std::vector<std::unique_ptr<Action>> actions_;"
    declaration = "  void check_mobius_heat_current(bool requested);"
    marker = "mobius_allows_total_virial"
    # Require the known run and measure anchors before patching any file.
    if marker not in run and (run.count(start) != 1 or run.count(step) != 1 or
                              measure.count(member) != 1 or header.count(declaration) != 1):
        return force, header, run, None

    measure = _once(measure, marker, member, '''  // Total virial is valid only when all active actions use global thermo
  // or positions and velocities. Any other action keeps per-atom values.
#if defined(GPUMD_MOBIUS) && defined(MOBIUS_FP32)
public:
  bool mobius_allows_total_virial() const
  {
    for (const auto& action : actions_) {
      if (action->action_name != "dump_thermo" && action->action_name != "dump_restart")
        return false;
    }
    return true;
  }
private:
#endif
''' + member)
    header = _once(header, "set_mobius_total_virial", declaration,
                   declaration + "\n#ifdef MOBIUS_FP32\n"
                   "  bool set_mobius_total_virial(bool permitted);\n#endif")
    if "bool Force::set_mobius_total_virial" not in force:
        force += '''
#if defined(GPUMD_MOBIUS) && defined(MOBIUS_FP32)
bool Force::set_mobius_total_virial(bool permitted)
{
  bool enabled = false;
  for (const auto& potential : potentials) {
    auto* model = dynamic_cast<Mobius*>(potential.get());
    if (!model) continue;
    enabled = permitted && potentials.size() == 1;
    model->set_total_virial(enabled);
  }
  return enabled;
}
#endif
'''
    run = _once(run, '#include <cstdlib>', '#include <chrono>',
                '#include <chrono>\n#include <cstdlib>')
    run = _once(run, "const bool mobius_total_virial", start, start + '''
#if defined(GPUMD_MOBIUS) && defined(MOBIUS_FP32)
  // NVE thermo reduces full-system component sums. Keep per-atom virials
  // for every other ensemble, group-restricted run, or unrecognised action.
  const char* requested = std::getenv("RUNE_MOBIUS_TOTAL_VIRIAL");
  const bool mobius_total_virial = requested && std::string(requested) == "1" &&
      number_of_steps > 1 && integrate.get_type() == EnsembleType::NVE &&
      integrate.get_fixed_group() == -1 && integrate.get_move_group() == -1 &&
      measure.mobius_allows_total_virial();
#endif
''')
    run = _once(run, "const bool mobius_total_active", step, '''    measure.pre_force(step, time_step, integrate, group, atom, box, force);
#if defined(GPUMD_MOBIUS) && defined(MOBIUS_FP32)
    // Scope permission to exactly this force call. The final step preserves
    // all atomic values for post-run consumers and later run.in commands.
    const bool mobius_total_active = mobius_total_virial && step+1<number_of_steps &&
        force.set_mobius_total_virial(true);
    if (mobius_total_active && step == 0)
      printf("Möbius FP32 total virial enabled for interior NVE steps.\\n");
#endif
    compute_force();
#if defined(GPUMD_MOBIUS) && defined(MOBIUS_FP32)
    if (mobius_total_active) force.set_mobius_total_virial(false);
#endif''')
    return force, header, run, measure


def install_gpumd(path):
    root = Path(path).resolve()
    native = Path(__file__).with_name("src")
    paths = {
        "force": root / "src/force/force.cu",
        "header": root / "src/force/force.cuh",
        "run": root / "src/main_gpumd/run.cu",
        "cmake": root / "CMakeLists.txt",
    }
    texts = {key: value.read_text(encoding="utf-8") for key, value in paths.items()}
    force = texts["force"]
    if 'new Mobius(' in force and 'strcmp(potential_name, "mobius")' not in force:
        raise ValueError("Use a clean GPUMD source copy to install the Möbius potential.")
    force = _once(force, '#include "mobius/mobius.cuh"', '#include "force.cuh"',
                  '#include "force.cuh"\n#ifdef GPUMD_MOBIUS\n#include "mobius/mobius.cuh"\n#endif')
    anchor = '  if (strcmp(potential_name, "tersoff_1989") == 0) {'
    force = _once(force, 'strcmp(potential_name, "mobius")', anchor,
        '#ifdef GPUMD_MOBIUS\n'
        '  if (strcmp(potential_name, "mobius") == 0) {\n'
        '    potential.reset(new Mobius(tokens[1].c_str(), number_of_atoms));\n'
        '    if (mobius_heat_current_requested_ &&\n'
        '        !static_cast<Mobius*>(potential.get())->supports_heat_current())\n'
        '      PRINT_INPUT_ERROR("This Möbius architecture does not yet support heat-current/HNEMD observables.");\n'
        '  } else\n#endif\n' + anchor)
    if "void Force::check_mobius_heat_current" not in force:
        force += '''
#ifdef GPUMD_MOBIUS
void Force::check_mobius_heat_current(bool requested)
{
  mobius_heat_current_requested_ = mobius_heat_current_requested_ || requested;
  if (!mobius_heat_current_requested_) return;
  for (const auto& potential : potentials) {
    const auto* model = dynamic_cast<const Mobius*>(potential.get());
    if (model && !model->supports_heat_current())
      PRINT_INPUT_ERROR("This Möbius architecture does not yet support heat-current/HNEMD observables.");
  }
}
#endif
'''
    header = _once(texts["header"], "mobius_heat_current_requested_", "  Force(void);",
        '  Force(void);\n#ifdef GPUMD_MOBIUS\n'
        '  void check_mobius_heat_current(bool requested);\n'
        '  bool mobius_heat_current_requested_ = false;\n#endif')
    run = texts["run"]
    marker = "// Möbius multi-hop heat-current boundary."
    insertion = '''
#ifdef GPUMD_MOBIUS
  // Möbius multi-hop heat-current boundary.
  bool mobius_heat = tokens[0] == "compute_hac" || tokens[0] == "compute_hnemd" ||
                           tokens[0] == "compute_hnemdec" || tokens[0] == "compute_shc";
  if (tokens[0] == "compute")
    for (const auto& token : tokens) mobius_heat = mobius_heat || token == "jp";
  force.check_mobius_heat_current(mobius_heat);
#endif
'''
    if marker not in run:
        pattern = r"(void Run::parse_one_keyword\([^{}]+\)\s*\{)"
        matches = list(re.finditer(pattern, run))
        if len(matches) != 1:
            raise ValueError("Unsupported GPUMD Run::parse_one_keyword signature.")
        position = matches[0].end()
        run = run[:position] + insertion + run[position:]
    force, header, run, measure = _total_virial_hook(root, force, header, run)
    if measure is not None:
        paths["measure"] = root / "src/measure/measure.cuh"
        texts["measure"] = paths["measure"].read_text(encoding="utf-8")

    cmake = texts["cmake"]
    if 'option(GPUMD_MOBIUS ' not in cmake:
        cmake += '''
# Optional RUNE Möbius native CUDA evaluator.
option(GPUMD_MOBIUS "Build the RUNE Möbius potential" OFF)
if(GPUMD_MOBIUS)
  file(GLOB MOBIUS_SOURCES CONFIGURE_DEPENDS src/force/mobius/*.cu)
  target_sources(gpumd PRIVATE ${MOBIUS_SOURCES})
  target_compile_definitions(gpumd PRIVATE GPUMD_MOBIUS=1)
endif()
'''
    if 'option(GPUMD_MOBIUS_FP32 ' not in cmake:
        cmake += '''
option(GPUMD_MOBIUS_FP32 "Evaluate the RUNE Möbius potential in single precision" OFF)
if(GPUMD_MOBIUS AND GPUMD_MOBIUS_FP32)
  target_compile_definitions(gpumd PRIVATE MOBIUS_FP32=1)
endif()
'''
    source_files = sorted(native.glob("*.cu")) + sorted(native.glob("*.cuh"))
    required = {"mobius.cu", "mobius.cuh", "kernels.cuh", "network.cu", "descriptor.cu",
                "message.cu", "equivariant.cu", "force.cu", "gate_spline.cuh",
                "earth_descriptor.cuh", "earth_walk.cuh", "zbl.cuh"}
    if not required.issubset({p.name for p in source_files}):
        raise ValueError("The complete native Möbius source set is required before installation.")
    # Validate every patch before changing the explicitly selected source copy.
    patched = {"force": force, "header": header, "run": run, "cmake": cmake}
    if measure is not None:
        patched["measure"] = measure
    for key, value in patched.items():
        if value != texts[key]:
            paths[key].write_text(value, encoding="utf-8")
    target = root / "src/force/mobius"
    target.mkdir(exist_ok=True)
    for source in source_files:
        destination = target / source.name
        if not destination.exists() or source.read_bytes() != destination.read_bytes():
            # The source checkout can have older timestamps than compiled
            # objects; changed content must get a fresh destination timestamp.
            shutil.copyfile(source, destination)
    (root / "src/makefile_mobius").write_text(
        """# Use only in an independent GPUMD source copy.
include makefile
# Match GPUMD's CMake CUDA dialect when Make defaults to C++14.
override CFLAGS := $(subst -std=c++14,-std=c++17,$(CFLAGS))
override CFLAGS += -DGPUMD_MOBIUS=1
MOBIUS_FP32 ?= 0
ifeq ($(MOBIUS_FP32),1)
override CFLAGS += -DMOBIUS_FP32=1
else ifneq ($(MOBIUS_FP32),0)
$(error MOBIUS_FP32 must be 0 or 1)
endif

# Rebuild all users of the precision-dependent tensor layout when the flag changes.
MOBIUS_STAMP := force/mobius/.precision-$(MOBIUS_FP32)
# A freshly created stamp can share a timestamp with the previous objects.
# Treat it as phony for the invocation that switches precision.
ifeq ($(wildcard $(MOBIUS_STAMP)),)
.PHONY: $(MOBIUS_STAMP)
endif
$(MOBIUS_STAMP):
\t@$(RM) force/mobius/.precision-0 force/mobius/.precision-1
\t@echo $(MOBIUS_FP32) > $@

MOBIUS_OBJECTS = $(patsubst %.cu,%.o,$(wildcard force/mobius/*.cu))
$(MOBIUS_OBJECTS) force/force.o main_gpumd/run.o: $(wildcard force/mobius/*.cuh) $(MOBIUS_STAMP)
gpumd: $(MOBIUS_OBJECTS)
""", encoding="utf-8")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpumd_source", type=Path)
    args = parser.parse_args()
    root = install_gpumd(args.gpumd_source)
    print(f"Installed optional Möbius sources in {root}.")
    print("Configure an independent build with -DGPUMD_MOBIUS=ON.")
    print("Alternatively, in its src directory: make -f makefile_mobius gpumd.")


if __name__ == "__main__":
    main()
