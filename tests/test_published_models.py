"""Check the published Möbius recipes and fixed FP64 ASE predictions."""

from pathlib import Path
import unittest

import numpy as np
import torch
from ase import Atoms

from rune.cli.run import load_config, load_plugin
from rune.potential import plugin


_MODELS = Path(__file__).resolve().parents[1] / "models"

_ARCHITECTURES = {
    "mobius-oam-earth": (0, 0),
    "mobius-oam-mars": (4, 0),
    "mobius-oam-moon": (0, 2),
    "mobius-oam-titan": (4, 2),
}

# CPU ASE predictions for the published weights promoted to FP64.
# Stress uses ASE Voigt order (xx, yy, zz, yz, xz, xy).
_REFERENCE = {
    "mobius-oam-earth": {
        "energy": -17.2412151743798,
        "forces": [
            [0.35377347626472, 1.57151161691046, 0.49894619637713],
            [-0.71451310824431, -1.03672052653795, -0.23995135952797],
            [0.36073963197959, -0.53479109037250, -0.25899483684916],
        ],
        "stress": [
            0.04743332523679, 0.06991712146691, -0.00321015870525,
            0.00017495782173, -0.00322602247713, 0.01772104153515,
        ],
    },
    "mobius-oam-mars": {
        "energy": -17.21818498047417,
        "forces": [
            [0.32666693314916, 1.69580592994506, 0.39783991009623],
            [-0.80580959997120, -1.19911251230866, -0.19454120123928],
            [0.47914266682203, -0.49669341763640, -0.20329870885695],
        ],
        "stress": [
            0.04731188437444, 0.07322137085119, 0.00011837595327,
            -0.00122931408129, -0.00428729977532, 0.00847498655453,
        ],
    },
    "mobius-oam-moon": {
        "energy": -17.076175222573625,
        "forces": [
            [0.53979853986651, 1.63873987455010, 0.38265361850979],
            [-0.82749099680063, -1.24360470606950, -0.16117718190224],
            [0.28769245693412, -0.39513516848059, -0.22147643660755],
        ],
        "stress": [
            0.05038004123089, 0.07704121352224, 0.00520876879223,
            -0.00140919388297, -0.00261624001469, 0.01382088090582,
        ],
    },
    "mobius-oam-titan": {
        "energy": -17.216974602354878,
        "forces": [
            [0.76724494778702, 2.25802214437398, 0.46356746252404],
            [-1.09534298739900, -1.45988959303465, -0.13747878295867],
            [0.32809803961198, -0.79813255133933, -0.32608867956537],
        ],
        "stress": [
            0.07134191877114, 0.09371424364952, 0.00265975947982,
            -0.00067603015639, -0.00330889546738, 0.01156700016689,
        ],
    },
}


class PublishedModelTests(unittest.TestCase):
    def test_recipes_match_checkpoint(self):
        self.assertEqual(set(_ARCHITECTURES), set(_REFERENCE))
        for name, architecture in _ARCHITECTURES.items():
            root = _MODELS / name
            checkpoint = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
            for stage in ("pretrain", "finetune"):
                with self.subTest(model=name, stage=stage):
                    config = load_config(root / "recipes" / stage)["model"]
                    self.assertEqual(config["plugin"], "rune.potential")
                    self.assertEqual(checkpoint["plugin"]["reference"], config["plugin"])
                    params = load_plugin(config["plugin"]).resolve_params(config["params"])
                    self.assertEqual(params, checkpoint["model_params"])
                    self.assertEqual((params["state_l_max"], params["message_layers"]), architecture)
                    self.assertEqual((params["angular_channels"], params["message_dim"]), (32, 192))

    def test_published_ase_predictions(self):
        # The skew cell exercises periodic images and nonzero shear stresses.
        atoms = Atoms(
            "SiO2",
            positions=[[1.3, 1.4, 1.6], [2.9, 1.45, 1.41], [0.72, 2.9, 1.94]],
            cell=[[4.2, 0, 0], [0.2, 4.1, 0], [0.3, 0.25, 4.45]],
            pbc=True,
        )
        for name, expected in _REFERENCE.items():
            with self.subTest(model=name):
                atoms.calc = plugin.build_calculator(_MODELS / name / "model.pt", device="cpu")
                atoms.calc.model.double()
                atoms.calc.batch_builder.dtype = torch.float64
                atoms.calc.calculate(atoms, ["energy", "forces", "stress"])
                for key, reference in expected.items():
                    np.testing.assert_allclose(
                        atoms.calc.results[key], reference, rtol=1e-10, atol=1e-11, err_msg=key
                    )


if __name__ == "__main__":
    unittest.main()
