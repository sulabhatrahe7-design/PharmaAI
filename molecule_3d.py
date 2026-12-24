import io
import numpy as np
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import AllChem
from mpl_toolkits.mplot3d import Axes3D


def generate_3d_image(smiles):
    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError("Invalid molecular structure")

    molecule = Chem.AddHs(molecule)

    params = AllChem.ETKDGv3()
    params.randomSeed = 42

    result = AllChem.EmbedMolecule(molecule, params)

    if result != 0:
        raise ValueError("3D structure generation failed")

    AllChem.MMFFOptimizeMolecule(molecule)

    conformer = molecule.GetConformer()
    positions = np.array([
        list(conformer.GetAtomPosition(i))
        for i in range(molecule.GetNumAtoms())
    ])

    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(111, projection="3d")

    colors = {
        "C": "#303030",
        "O": "#FF3030",
        "N": "#3050F8",
        "H": "#EEEEEE",
        "S": "#FFD700",
        "P": "#FF8000"
    }

    sizes = {
        "C": 100,
        "O": 130,
        "N": 130,
        "H": 35,
        "S": 150,
        "P": 150
    }

    for atom in molecule.GetAtoms():
        i = atom.GetIdx()
        symbol = atom.GetSymbol()

        ax.scatter(
            positions[i, 0],
            positions[i, 1],
            positions[i, 2],
            color=colors.get(symbol, "#AA55AA"),
            s=sizes.get(symbol, 100),
            edgecolors="white",
            linewidths=0.5,
            depthshade=True
        )

    for bond in molecule.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        ax.plot(
            [positions[i, 0], positions[j, 0]],
            [positions[i, 1], positions[j, 1]],
            [positions[i, 2], positions[j, 2]],
            color="#AAAAAA",
            linewidth=2
        )

    ax.set_title(
        "3D Molecular Structure",
        color="white",
        fontsize=20,
        pad=20
    )

    ax.set_facecolor("#101827")
    fig.patch.set_facecolor("#101827")
    ax.set_axis_off()

    output = io.BytesIO()

    fig.savefig(
        output,
        format="png",
        dpi=480,
        facecolor=fig.get_facecolor(),
    )

    plt.close(fig)
    output.seek(0)

    return output.getvalue()