"""Molecule visualization utilities built on RDKit and PIL."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from rdkit import Chem
from rdkit.Chem.Draw import MolToImage, MolsToGridImage


def mol_to_image(smiles: str, size: tuple[int, int] = (300, 300)) -> Image.Image:
    """Render a molecule as a PIL Image.

    If *smiles* is invalid an empty image of the requested *size* is returned.
    """
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return Image.new("RGB", size, (255, 255, 255))
    return MolToImage(mol, size=size)


def mol_grid_image(
    smiles_list: list[str],
    mols_per_row: int = 4,
    size: tuple[int, int] = (300, 300),
    legends: list[str] | None = None,
) -> Image.Image:
    """Render a grid of molecules as a single PIL Image.

    Invalid SMILES entries produce blank cells.  If *legends* is provided
    it must have the same length as *smiles_list*; each string is drawn
    below the corresponding molecule.
    """
    mols: list[Chem.Mol | None] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi) if smi else None
        mols.append(mol)

    grid_legends = legends if legends is not None else [s for s in smiles_list]

    img = MolsToGridImage(
        mols,
        molsPerRow=mols_per_row,
        subImgSize=size,
        legends=grid_legends,
    )
    # MolsToGridImage may return a PIL Image or an IPython SVG depending on
    # the RDKit build.  Ensure we always return a PIL Image.
    if not isinstance(img, Image.Image):
        # Fallback: draw individually and tile manually.
        from io import BytesIO

        buf = BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return Image.open(buf)
    return img


def save_mol_image(
    smiles: str,
    path: str,
    size: tuple[int, int] = (300, 300),
) -> None:
    """Render a molecule and save the image to *path*.

    Parent directories are created automatically.  The output format is
    inferred from the file extension (PNG by default).
    """
    img = mol_to_image(smiles, size=size)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(dest))
