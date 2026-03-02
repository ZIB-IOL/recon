from __future__ import annotations

import json
import os
import pickle
import random

import numpy as np
import rdkit
import torch
import torch.nn.functional as F
from e3nn.o3 import Irreps, spherical_harmonics
from rdkit import Chem
from rdkit.Chem import rdMolAlign
from torch_geometric.data import Data
from torch_geometric.nn import radius_graph
from torch_scatter import scatter
from tqdm import tqdm

from recon.geom.data.matrix_fisher import create_axis_aligned_F, sample_matrix_fisher


ATOM_TYPE_TO_INDEX = {"H": 0, "C": 1, "N": 2, "O": 3, "F": 4}

# Legacy global used by `filter_by_n_of_conformers` to locate the rdkit folder.
# External scripts override this (e.g. dataset builders).
root = "./datasets"


def get_O3_attr(pos, edge_index, lmax_attr=3):
    """Spherical harmonics up to lmax_attr + node_attr as mean of edge_attr.
    Also return squared distance per edge (edge_dist)."""
    rel_pos = pos[edge_index[0]] - pos[edge_index[1]]
    edge_dist = rel_pos.pow(2).sum(dim=-1, keepdim=True)
    attr_irreps = Irreps.spherical_harmonics(lmax_attr)
    edge_attr = spherical_harmonics(attr_irreps, rel_pos, normalize=True, normalization="component")
    node_attr = scatter(edge_attr, edge_index[1], dim=0, reduce="mean")
    return edge_attr, node_attr, edge_dist


def count_atoms_from_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return mol.GetNumAtoms()


def filter_by_n_of_conformers(summary_dict, min_n_conformers=1300, max_n_conformers=None, *, dataset_root: str | None = None):
    total_molecules = len(summary_dict)
    count = 0
    error_count = 0
    atom_counts = []
    total_n_conformers = 0
    max_conformers = 0
    max_conformers_smiles = None
    subset_paths = []
    dataset_root = root if dataset_root is None else dataset_root

    for smiles in list(summary_dict.keys()):
        data = summary_dict[smiles]
        try:
            if "uniqueconfs" not in data:
                continue
            num_confs = data["uniqueconfs"]
            if num_confs >= min_n_conformers and (max_n_conformers is None or num_confs <= max_n_conformers):
                total_n_conformers += num_confs
                count += 1
                num_atoms = count_atoms_from_smiles(smiles)
                if num_atoms is not None:
                    atom_counts.append(num_atoms)
                if num_confs > max_conformers:
                    max_conformers = num_confs
                    max_conformers_smiles = smiles
                pickle_path = os.path.join(dataset_root, "rdkit_folder", data["pickle_path"])
                if os.path.isfile(pickle_path):
                    subset_paths.append(pickle_path)
        except Exception as e:
            error_count += 1
            print(f"Error processing SMILES {smiles}: {str(e)}")
            print(f"Data: {data}")

    print(f"\nTotal molecules: {total_molecules}")
    max_conf_str = "unlimited" if max_n_conformers is None else str(max_n_conformers)
    print(f"\nMolecules with conformers between {min_n_conformers} and {max_conf_str}:")
    print(f"Total number of conformers: {total_n_conformers}")
    print(f"Max number of conformers: {max_conformers}")
    print(f"Max conformers SMILES: {max_conformers_smiles}")
    print(f"Error count: {error_count}")
    print("-" * 40)
    percentage = (count / total_molecules) * 100
    print(f"> {min_n_conformers:2d} to {max_conf_str} conformers: {count:6d} molecules ({percentage:.2f}%)")

    if atom_counts:
        avg_atoms = np.mean(atom_counts)
        std_atoms = np.std(atom_counts)
        min_atoms = np.min(atom_counts)
        max_atoms = np.max(atom_counts)
        print(f"\nAtom count statistics for molecules with {min_n_conformers} to {max_conf_str} conformers:")
        print(f"Average atoms: {avg_atoms:.2f} ± {std_atoms:.2f}")
        print(f"Range: {min_atoms} to {max_atoms} atoms")

    return subset_paths


def filter_and_align_conformers(conformers, min_energy_conformer, rmsd_threshold):
    valid_confs = []
    ref_mol = min_energy_conformer["rd_mol"]
    ref_smi = Chem.MolToSmiles(Chem.RemoveHs(ref_mol), canonical=True)

    for conf in conformers:
        rd_mol = conf["rd_mol"]
        prb_smi = Chem.MolToSmiles(Chem.RemoveHs(rd_mol), canonical=True)
        if prb_smi != ref_smi:
            continue
        rmse = rdMolAlign.GetBestRMS(rd_mol, ref_mol, maxMatches=1000)
        if rmse > rmsd_threshold:
            continue
        rdMolAlign.AlignMol(rd_mol, ref_mol)
        valid_confs.append(conf)
    return valid_confs


def build_data_for_conf(
    i,
    valid_confs,
    coords_aligned,
    R_all,
    assigned_F,
    edge_indices,
    smile,
    lmax_attr,
):
    conf = valid_confs[i]
    conf_id = conf["geom_id"]
    energy = conf["relativeenergy"]
    symbol_list = [conf["rd_mol"].GetAtomWithIdx(a).GetSymbol() for a in range(conf["rd_mol"].GetNumAtoms())]
    type_indices = [ATOM_TYPE_TO_INDEX.get(sym, 0) for sym in symbol_list]
    x = F.one_hot(torch.tensor(type_indices), num_classes=5).float()

    if R_all is not None:
        R_sample = R_all[i]
        coords_i = coords_aligned[i] @ R_sample.T
    else:
        R_sample = None
        coords_i = coords_aligned[i]

    edge_index_i = edge_indices[i]
    edge_attr, node_attr, edge_dist = get_O3_attr(coords_i, edge_index_i, lmax_attr=lmax_attr)

    data = Data(
        x=x,
        pos=coords_i,
        edge_index=edge_index_i,
        edge_attr=edge_attr,
        node_attr=node_attr,
        additional_message_features=edge_dist,
        smiles=smile,
    )
    data.conf_id = conf_id
    data.energy = energy
    if R_sample is not None:
        data.F_matrix = torch.tensor(assigned_F, dtype=torch.float)
        data.R_sample = R_sample
    return data


def create_dataset(
    subset_paths,
    path_save="./geom_dataset",
    min_n_conformers=600,
    rmsd_threshold=0.5,
    F_matrices=None,
    radius=2.0,
    lmax_attr=3,
    *,
    max_molecules: int | None = None,
):
    """Create GEOM-QM9 dataset with optional Matrix-Fisher augmentation."""
    if F_matrices is None:
        F_matrices = []
    os.makedirs(path_save, exist_ok=True)

    resulting_conformers_train = []
    resulting_conformers_val = []
    resulting_conformers_test = []

    kept_molecules = 0
    processed_molecules = 0

    for mol_path in tqdm(subset_paths, desc="Processing molecule pickles"):
        processed_molecules += 1
        if max_molecules is not None and processed_molecules > max_molecules:
            break

        with open(mol_path, "rb") as f:
            mol_dict = pickle.load(f)

        smile = mol_dict.get("smiles", None)
        if smile is None:
            continue

        conformers = mol_dict["conformers"]
        if len(conformers) < min_n_conformers:
            continue
        min_energy_conf = min(conformers, key=lambda x: x["relativeenergy"])
        valid_confs = filter_and_align_conformers(conformers, min_energy_conf, rmsd_threshold)
        if len(valid_confs) < min_n_conformers:
            continue

        kept_molecules += 1

        coords_aligned = []
        for conf in valid_confs:
            rd_mol = conf["rd_mol"]
            tmp_coords = []
            for atom_idx in range(rd_mol.GetNumAtoms()):
                pos = rd_mol.GetConformer().GetAtomPosition(atom_idx)
                tmp_coords.append([pos.x, pos.y, pos.z])
            coords_aligned.append(tmp_coords)
        coords_aligned = torch.tensor(coords_aligned, dtype=torch.float)

        assigned_F = random.choice(F_matrices) if F_matrices else None

        if assigned_F is not None:
            R_all = sample_matrix_fisher(assigned_F, n_samples=len(valid_confs))
            R_all = torch.tensor(R_all, dtype=torch.float)
        else:
            R_all = None

        edge_indices = []
        for i in range(len(valid_confs)):
            edge_index_i = radius_graph(coords_aligned[i], r=radius, loop=False)
            edge_indices.append(edge_index_i)

        data_list = []
        for i in range(len(valid_confs)):
            data = build_data_for_conf(
                i,
                valid_confs,
                coords_aligned,
                R_all,
                assigned_F,
                edge_indices,
                smile,
                lmax_attr,
            )
            data_list.append(data)

        if len(data_list) < min_n_conformers:
            continue

        random.shuffle(data_list)
        n_total = len(data_list)
        n_train = int(0.8 * n_total)
        n_val = int(0.1 * n_total)

        resulting_conformers_train.extend(data_list[:n_train])
        resulting_conformers_val.extend(data_list[n_train : n_train + n_val])
        resulting_conformers_test.extend(data_list[n_train + n_val :])

    dataset_name = os.path.basename(path_save)
    torch.save(resulting_conformers_train, os.path.join(path_save, f"{dataset_name}_train.pt"))
    torch.save(resulting_conformers_val, os.path.join(path_save, f"{dataset_name}_val.pt"))
    torch.save(resulting_conformers_test, os.path.join(path_save, f"{dataset_name}_test.pt"))

    print(f"[geom] processed molecules: {processed_molecules}")
    print(f"[geom] kept molecules: {kept_molecules}")
    print(f"[geom] conformers: train={len(resulting_conformers_train)} val={len(resulting_conformers_val)} test={len(resulting_conformers_test)}")


if __name__ == "__main__":
    root = "./datasets"
    path_summary = os.path.join(root, "rdkit_folder/summary_qm9.json")
    min_n_conformers = 64
    max_n_conformers = None
    rmsd_threshold = 1.5
    F_matrices = [
        create_axis_aligned_F("z", main_s=100, other_s=0.001),
        create_axis_aligned_F("y", main_s=100, other_s=0.001),
        create_axis_aligned_F("x", main_s=100, other_s=0.001),
    ]

    if max_n_conformers is not None:
        dataset_name = f"geom_rmsd{str(rmsd_threshold)}_n{str(min_n_conformers)}-{str(max_n_conformers)}_F3axes"
    else:
        dataset_name = f"geom_rmsd{str(rmsd_threshold)}_n{str(min_n_conformers)}_F3axes"

    with open(path_summary, "r") as f:
        qm9_summary = json.load(f)

    subset_paths = filter_by_n_of_conformers(qm9_summary, min_n_conformers=min_n_conformers, max_n_conformers=max_n_conformers)
    create_dataset(
        subset_paths,
        path_save=f"./{dataset_name}",
        min_n_conformers=min_n_conformers,
        rmsd_threshold=rmsd_threshold,
        F_matrices=F_matrices,
        radius=2.0,
        lmax_attr=3,
    )

