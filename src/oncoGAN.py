#!/usr/local/bin/python3

import sys
sys.path.append('/oncoGAN/models')

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import os
import re
import tempfile
import shutil
from time import time
import click
import pickle
import json
import copy
import itertools
import subprocess
from multiprocessing import Pool, set_start_method
import random
import pandas as pd
import numpy as np
from typing import Literal, NamedTuple, Sequence
from datetime import date
from liftover import ChainFile
from tqdm import tqdm
from pyfaidx import Fasta
import pyranges as pr
from cna_annotation import TumorGenome, norm_chr

VERSION = "1.0.0"

default_tumors:list[str] = ["Biliary-AdenoCA","Bladder-TCC","Bone-Leiomyo","Bone-Osteosarc","Breast-AdenoCa","Cervix-SCC","CNS-GBM","CNS-Medullo","CNS-Oligo","CNS-PiloAstro","ColoRect-AdenoCA","Eso-AdenoCa","Head-SCC","Kidney-ChRCC","Kidney-RCC","Liver-HCC","Lung-AdenoCA","Lung-SCC","Lymph-BNHL","Lymph-CLL","Myeloid-MPN","Ovary-AdenoCA","Panc-AdenoCA","Panc-Endocrine","Prost-AdenoCA","Skin-Melanoma","Stomach-AdenoCA","Thy-AdenoCA","Uterus-AdenoCA"]
long_indel_cols:list[str] = ["medium_ins", "big_ins", "medium_del", "big_del"]
default_cna_tumors:dict[str, list[str]] = {
    "Biliary-AdenoCA": ["main"], 
    "Bladder-TCC": ["BLCA"],
    "Bone-Leiomyo": ["main"],
    "Bone-Osteosarc": ["main"],
    "Breast-AdenoCa": ["BRCA"],
    "Cervix-SCC": ["CESC"],
    "CNS-GBM": ["GBM"],
    "CNS-Medullo": ["main"],
    "CNS-Oligo": ["LGG"],
    "CNS-PiloAstro": ["main"],
    "ColoRect-AdenoCA": ["COAD", "READ"],
    "Eso-AdenoCa": ["ESCA"],
    "Head-SCC": ["HNSC"],
    "Kidney-ChRCC": ["main"],
    "Kidney-RCC": ["KIRC"],
    "Liver-HCC": ["LIHC"],
    "Lung-AdenoCA": ["LUAD"],
    "Lung-SCC": ["LUSC"],
    "Lymph-BNHL": ["main"],
    "Lymph-CLL": ["main"],
    "Myeloid-MPN": ["main"],
    "Ovary-AdenoCA": ["OV"],
    "Panc-AdenoCA": ["PAAD"],
    "Panc-Endocrine": ["main"],
    "Prost-AdenoCA": ["PRAD"],
    "Skin-Melanoma": ["SKCM"],
    "Stomach-AdenoCA": ["STAD"],
    "Thy-AdenoCA": ["main"],
    "Uterus-AdenoCA": ["UCEC"]
}

#################
# Miscellaneous #
#################

def parse_clones(clones:str) -> list[tuple[float, str|None]]:

    """
    Parse the clone structure defined by the user (--clones option or 'Clones' column of the template). Each comma separated value defines a subclone (C1, C2... in order)
    and the fraction of tumor cells that belong only to it at the end of the simulation, optionally with its parent (e.g. C0>C1:0.4,C1>C2:0.2,C3:0.3).
    Subclones without parent descend from a random previous clone. '0' means no subclones
    """

    clones = str(clones).replace(' ', '')
    if clones == '0':
        return []

    structure:list[tuple[float, str|None]] = []
    for clone_i, value in enumerate(clones.split(','), start=1):
        # Format: <clone>:<fraction> or <parent>><clone>:<fraction>
        name, separator, fraction_str = value.rpartition(':')
        if not separator:
            raise ValueError(f"Each subclone must be '<clone>:<fraction>' or '<parent>><clone>:<fraction>' (e.g. C0>C1:0.4,C1>C2:0.2), not '{value}' in '{clones}'")
        parent, _, clone_id = name.upper().rpartition('>')
        if clone_id != f"C{clone_i}":
            raise ValueError(f"Subclones must be defined in order (C1, C2...): value {clone_i} must define C{clone_i}, not '{value}' in '{clones}'")
        try:
            fraction:float = float(fraction_str)
        except ValueError:
            raise ValueError(f"Clone fractions must be numbers (e.g. C0>C1:0.4), not '{fraction_str}' in '{clones}'")
        if fraction <= 0 or fraction > 1:
            raise ValueError(f"Clone fractions must be between 0 and 1, not '{fraction_str}' in '{clones}'")
        # The parent must be the truncal clone or a previous subclone
        if parent and parent not in [f"C{i}" for i in range(clone_i)]:
            raise ValueError(f"The parent of C{clone_i} must be one of {', '.join(f'C{i}' for i in range(clone_i))}, not '{parent}' in '{clones}'")
        structure.append((fraction, parent if parent else None))

    if sum(fraction for fraction, _ in structure) > 1 + 1e-9:
        raise ValueError(f"The sum of the clone fractions can't be higher than 1: '{clones}'")

    return structure

def validate_template(template:str, default_tumors:list[str]) -> pd.DataFrame:

    """
    Check that the template file provided by the user is correct
    """

    df:pd.DataFrame = pd.read_csv(template, dtype={"Clones": str})

    # Check "tumor" values exist in default_tumors
    invalid_tumors:set = set(df["Tumor"]) - set(default_tumors)
    if invalid_tumors:
        raise ValueError(f"Invalid tumor values found: {sorted(invalid_tumors)}. Run 'availTumors' subcommand to check the list of available tumors.")
    
    # Check "NinT" is float between [0, 1]
    df["NinT"] = pd.to_numeric(df["NinT"], errors="coerce").fillna(0)
    invalid_nint:pd.Series = (df["NinT"] < 0) | (df["NinT"] > 1)
    if invalid_nint.any():
        bad_rows:pd.DataFrame = df.loc[invalid_nint, ["NinT"]]
        raise ValueError(f"'NinT' must be a float between 0 and 1. Invalid values found:\n{bad_rows}")

    # Check the clone structure of each donor (optional column, empty values use the '--clones' option or a random tree)
    if "Clones" not in df.columns:
        df["Clones"] = None
    for donor_id, donor_clones in zip(df["ID"], df["Clones"]):
        if not pd.isna(donor_clones):
            try:
                parse_clones(donor_clones)
            except ValueError as error:
                raise ValueError(f"Invalid 'Clones' value for donor {donor_id}: {error}")

    # Convert signature values to integers
    cols_to_int:pd.Index = df.columns.difference(["ID", "Tumor", "NinT", "Clones"])
    df[cols_to_int] = (df[cols_to_int].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int))

    # Long indels are simulated by the 5+ classes of the ID signatures, so medium/big indel columns from old templates are ignored
    df = df.drop(columns=long_indel_cols, errors='ignore')

    return df

def chrom2int(chrom:str) -> int:

    """
    Convert the chromosome to an integer
    """

    if chrom == 'X':
        return 23
    elif chrom == 'Y':
        return 24
    else:
        return int(chrom)

def chrom2str(chrom:int) -> str:

    """
    Convert the chromosome to a string
    """

    if chrom == 23:
        return 'X'
    elif chrom == 24:
        return 'Y'
    else:
        return str(chrom)

def hg19tohg38(vcf:pd.DataFrame) -> pd.DataFrame:

    """
    Convert hg19 coordinates to hg38
    """

    vcf_f = vcf.copy()
    converter:ChainFile = ChainFile('/.liftover/hg19ToHg38.over.chain.gz')
    for row in vcf_f.itertuples():
        chrom:str = str(row[1])
        pos:int = int(row[2])
        try:
            liftOver_result:tuple[str,int,str] = converter[chrom][pos][0]
            # Mutations in regions inverted between assemblies (their alleles would change) or in alternative contigs are removed
            if liftOver_result[2] == '-' or '_' in liftOver_result[0]:
                vcf_f.at[row.Index, '#CHROM'] = 'Remove'
            else:
                vcf_f.at[row.Index, '#CHROM'] = liftOver_result[0]
                vcf_f.at[row.Index, 'POS'] = liftOver_result[1]
        except IndexError:
            vcf_f.at[row.Index, '#CHROM'] = 'Remove'

    vcf_f = vcf_f[~vcf_f['#CHROM'].str.contains('Remove', na=False)]

    # Sort the VCF again, as some positions can change their order
    vcf_f = vcf_f.sort_values(by=['#CHROM', 'POS'], key=lambda col: col.map(lambda x: chrom2int(norm_chr(x))))
    return(vcf_f)

##########
# Models #
##########

def calo_forest_generation(load_dir:str, y_labels:list[str]|tuple[str,...]) -> pd.DataFrame:
    
    """
    Generate samples using Calo-Forest models
    """
    
    # Load the forest model
    model:str = os.path.join(load_dir, 'forest_model.pkl')
    with open(model, 'rb') as file:
        model_dict:dict = pickle.load(file)
    model_dict['model'].set_logdir(load_dir)
    model_dict['model'].set_solver_fn(model_dict['cfg']["solver"])
    reverse_mapping:dict = {v: k for k, v in model_dict['mapping'].items()}

    # Prepare the number and type of samples to generate
    y_labels_map:list[int] = [reverse_mapping[x] for x in y_labels]
    n:int = len(y_labels_map)
    y:np.ndarray = np.array(y_labels_map)

    # Generate the samples
    Xy_fake:np.ndarray = model_dict['model'].generate(batch_size=n, label_y=y)

    # Map back the labels to their original values
    Xy_fake_df:pd.DataFrame = pd.DataFrame.from_records(Xy_fake, columns=model_dict['columns'])
    pred_col:str = Xy_fake_df.columns[-1]
    Xy_fake_df[pred_col] = Xy_fake_df[pred_col].apply(lambda x: model_dict['mapping'][x])

    del model_dict #release model memory
    return Xy_fake_df

def dae_reconstruction(z:pd.DataFrame, dae_model:Literal['genomic_profile']) -> pd.DataFrame:
    
    """
    Function to reconstruct diffusion latent spaces using the DAE model
    """

    # Serialize the latent space
    z_serialized:bytes = pickle.dumps(z)

    # Run the reconstruction in another environment
    command:Sequence[str] = ['micromamba', 'run', '-n', 'dae',
                    'python3', '/oncoGAN/src/dae_reconstruction.py',
                    '--model', f'{dae_model}']
    reconstructed_serialized = subprocess.run(command,
                                              input=z_serialized,
                                              capture_output=True)
    
    # Load the results
    reconstructed:dict = pickle.loads(reconstructed_serialized.stdout)
    reconstructed_df:pd.DataFrame = pd.DataFrame(reconstructed['df'], columns=reconstructed['columns'])

    return reconstructed_df

###############
# Simulations #
###############

def simulate_counts(tumor_f:str, nCases_f:int) -> pd.DataFrame:

    """
    Function to generate the number of each type of mutation per case
    """

    def clean_counts_apply(row:pd.Series) -> pd.Series:

        """
        Apply function to adapt the raw counts from the generator
        """

        tumor:str = row['Tumor']
        for col in row.index[:-1]:
            val:float = round(row[col])
            stats:dict = tumor_stats.get(tumor, {}).get(col)

            if stats is None:
                row[col] = val
            elif stats.get('All_Zero', False):
                row[col] = 0
            elif val < stats['Min'] * 0.8:
                row[col] = 0
            elif val > stats['Max'] * 1.3:
                row[col] = np.nan
            else:
                row[col] = val
        return row
    
    # Prepare the list of donors to simulate
    nCases_x5:int = nCases_f * 5
    if tumor_f == "Lymph-CLL":
        mCases:int = round(nCases_x5*0.42)
        uCases:int = nCases_x5 - mCases
        cases_list:list[str] = ['Lymph-MCLL']*mCases + ['Lymph-UCLL']*uCases
    else:
        cases_list:list[str] = [tumor_f]*nCases_x5
    
    tumor_stats:dict = pd.read_pickle('/oncoGAN/trained_models/donor_characteristics/donor_characteristics_stats.pkl')

    # Generate and clean samples (round, min and max boundaries) until enough donors pass the boundaries
    counts:pd.DataFrame = pd.DataFrame()
    max_attempts:int = 10
    for _ in range(max_attempts):
        new_counts:pd.DataFrame = calo_forest_generation('/oncoGAN/trained_models/donor_characteristics', cases_list)
        new_counts = new_counts.apply(clean_counts_apply, axis=1).dropna()
        counts = pd.concat([counts, new_counts], ignore_index=True)
        if counts.shape[0] >= nCases_f:
            break
    else:
        raise RuntimeError(f"Unable to simulate {nCases_f} valid donors for {tumor_f} after {max_attempts} attempts (got {counts.shape[0]})")

    counts = counts.sample(n=nCases_f).reset_index(drop=True)

    # Long indels are already simulated by the 5+ classes of the ID signatures, so the medium/big indel counts are not used (they will be removed from the next model)
    counts = counts.drop(columns=long_indel_cols, errors='ignore')

    return counts

def simulate_sex(tumor_list_f:tuple[str, ...]) -> list[str]:

    """
    Simulate the sex of each donor
    """

    # Import the data
    tumor_list_f_updated:list[str] = ["Lymph-CLL" if tumor in {"Lymph-MCLL", "Lymph-UCLL"} else tumor for tumor in tumor_list_f]
    tumor_sex_df:pd.DataFrame = pd.read_csv('/oncoGAN/trained_models/xy_usage_ranks.txt', sep='\t')
    tumor_sex_list:list[str] = tumor_sex_df['label'].to_list()

    sex_list:list[str] = []
    for tumor in tumor_list_f_updated:
        tumor_sex_options:list[str] = [t[-1] for t in tumor_sex_list if t.startswith(tumor)]
        
        # Simulate sex
        if 'F' in tumor_sex_options and 'M' in tumor_sex_options:
            sex:str = "M" if random.random() < 0.5 else "F"
        elif 'F' in tumor_sex_options and 'M' not in tumor_sex_options:
            sex:str = "F"
        elif 'F' not in tumor_sex_options and 'M' in tumor_sex_options:
            sex:str = "M"
        else:
            # Tumor without sex information, so each donor keeps its position in the list
            sex:str = "M" if random.random() < 0.5 else "F"

        sex_list.append(sex)
            
    return sex_list

def simulate_signatures(counts_f:pd.DataFrame) -> dict:

    """
    Function to simulate the mutational signatures for each donor
    """
    
    def assign_indel_ref_alt_apply(context:str) -> tuple[str,str]:

        """
        Apply function to assign the correct reference and alternative allele for indels
        """

        ref_list:list[str] = []
        alt_list:list[str] = []
        size, indel_type, base, context_length = context.split(':')
        size:int = int(size)
        context_length:int = int(context_length)
        if size == 5:
            # 5+ classes: indel lengths sampled from the real indels of the same class. The sequence is taken from the reference genome when assigning the position
            lengths, weights = indel_5plus_lengths[context]
            ref_list = [str(length) for length in random.choices(lengths, weights=weights, k=5)]
        elif size == 1:
            # Cosmic references are C and T nucleotides, but real mutations can also be the complementary nucleotides
            if base == 'C':
                repeat_base:str = random.choice(['C', 'G'])
            elif base == 'T':
                repeat_base:str = random.choice(['A', 'T'])

            if indel_type == 'Del':
                ref_list.append(repeat_base*(context_length+1))
                alt_list.append(repeat_base*context_length)
            elif indel_type == 'Ins':
                ref_list.append(repeat_base*context_length)
                alt_list.append(repeat_base*(context_length+1))
        elif base == "R":
            for _ in range(5):
                repeat_base:str = ''
                for _ in range(int(size)):
                    repeat_base +=  random.choice(['A', 'C', 'G', 'T'])

                if indel_type == 'Del':
                    ref_list.append(repeat_base*(context_length+1))
                    alt_list.append(repeat_base*context_length)
                elif indel_type == 'Ins':
                    ref_list.append(repeat_base*context_length)
                    alt_list.append(repeat_base*(context_length+1))
        elif base == 'M': 
            for _ in range(5):
                repeat_base:str = ''
                for _ in range(size):
                    if len(repeat_base) == 0:
                        repeat_base +=  random.choice(['A', 'C', 'G', 'T'])
                    else:
                        repeat_base +=  random.choice([nt for nt in ['A', 'C', 'G', 'T'] if nt != repeat_base[-1]])

                ref1:str = repeat_base+repeat_base[:context_length]
                ref2:str = repeat_base[-context_length:]+repeat_base
                ref_list.append(f"{ref1}|{ref2}")
                # The alternative allele is not used for microhomologies, so it keeps the microhomology length
                alt_list.append(str(context_length))
        
        ref:str = ','.join(ref_list)
        alt:str = ','.join(alt_list)
        
        return (ref, alt)
    
    def reverse_complement_sbs(mut_df:pd.DataFrame) -> pd.DataFrame:

        """
        Function to compute the reverse complement of the context, reference and alternative alleles for half of the mutations
        """

        complement:dict = str.maketrans('ACGT', 'TGCA')
        rc_mask:np.ndarray = np.random.random(mut_df.shape[0]) < 0.5
        for col in ['contexts', 'ref', 'alt']:
            mut_df.loc[rc_mask, col] = mut_df.loc[rc_mask, col].map(lambda seq: seq.translate(complement)[::-1])

        return mut_df

    def process_mutations(mut_df:pd.DataFrame, mut_type:Literal['sbs', 'id']) -> pd.DataFrame:

        """
        Function to process the mutations associated with signatures
        """

        def distribute_diff_apply(group:pd.DataFrame) -> pd.DataFrame:

            """
            Apply function to calculate the difference between the observed and the expected number of mutations
            """
            
            total:int = int(group['total'].iloc[0])
            current:int = group['n'].sum()
            missing:int = total - current

            if missing > 0:
                idx:pd.Index = group['diff'].sample(frac=1).nlargest(missing).index
                group.loc[idx, 'n'] += 1

            return group
        
        # Normalize the context usage
        contexts:pd.DataFrame = mut_df.drop(columns=['signature', 'total'])
        normalized_contexts:pd.DataFrame = contexts.div(contexts.sum(axis=1), axis=0)
        normalized_contexts = pd.concat([mut_df['signature'], normalized_contexts], axis=1)
        
        # Pivot longer
        mut_df_long:pd.DataFrame = pd.melt(normalized_contexts, id_vars=['signature'], var_name='contexts', value_name='perc')
        
        # Calculate the number of mutations for each context
        mut_df_long['perc'] = pd.to_numeric(mut_df_long['perc'], errors='coerce')
        mut_df_long['total'] = pd.to_numeric(mut_df_long['signature'].map(row_features), errors='coerce')
        mut_df_long['exp'] = mut_df_long['perc'] * mut_df_long['total']
        mut_df_long['n'] = np.floor(mut_df_long['exp']).astype(int)
        mut_df_long['diff'] = mut_df_long['exp'] - mut_df_long['n']
        mut_df_long = mut_df_long.groupby('signature', group_keys=False).apply(distribute_diff_apply)
        mut_df_long = mut_df_long.drop(columns=['exp', 'diff'])
        mut_df_long_expanded:pd.DataFrame = mut_df_long.loc[mut_df_long.index.repeat(mut_df_long['n'].astype(int))].reset_index(drop=True)

        if mut_type == 'sbs':
            # Extract context, ref and alt bases
            mut_df_long_expanded[['pre', 'ref', 'alt', 'post']] = mut_df_long_expanded['contexts'].str.extract(r'([A-Z])\[([A-Z])>([A-Z])\]([A-Z])')
            mut_df_long_expanded['contexts'] = mut_df_long_expanded['pre'] + mut_df_long_expanded['ref'] + mut_df_long_expanded['post']
            mut_df_long_expanded = reverse_complement_sbs(mut_df_long_expanded)
            mut_df_processed:pd.DataFrame = mut_df_long_expanded[['signature', 'contexts', 'ref', 'alt']]
        elif mut_type == 'id':
            mut_df_long_expanded[['ref', 'alt']] = pd.DataFrame(mut_df_long_expanded['contexts'].apply(assign_indel_ref_alt_apply).tolist(), index=mut_df_long_expanded.index)
            mut_df_processed:pd.DataFrame = mut_df_long_expanded[['signature', 'contexts', 'ref', 'alt']]
            
        return mut_df_processed[['signature', 'contexts', 'ref', 'alt']]
    
    # Length distribution of the real indels of the 5+ classes (context -> lengths, counts)
    lengths_df:pd.DataFrame = pd.read_csv('/oncoGAN/trained_models/indel_5plus_lengths.tsv', sep='\t')
    indel_5plus_lengths:dict = {context: (group['length'].tolist(), group['count'].tolist()) for context, group in lengths_df.groupby('context')}

    # Count how many donors present each signature
    signatures2sim:pd.Series = (counts_f != 0).sum()

    # Prepare the list of signatures to simulate
    sbs_list:list[str] = [feature for feature, count in signatures2sim.items() for _ in range(count*100) if feature.startswith("SBS")]
    indel_list:list[str] = [feature for feature, count in signatures2sim.items() for _ in range(count*100) if feature.startswith("ID")]

    # Generate the signatures
    sbs:pd.DataFrame|None
    if len(sbs_list) > 0:
        sbs = calo_forest_generation('/oncoGAN/trained_models/sbs_context', sbs_list)
    else:
        sbs = None
    indels:pd.DataFrame|None
    if len(indel_list) > 0:
        indels = calo_forest_generation('/oncoGAN/trained_models/indel_context', indel_list)
    else:
        indels = None
    
    # Assign signatures for each donor
    nucleotides:list[str] = ['A', 'C', 'G', 'T']
    signatures_dict:dict = {}
    for donor_id, row in counts_f.iterrows():
        row_features:pd.Series = row[row != 0]
        total:int = row_features.sum()

        ## Create the empty dataframes
        signatures_donor_sbs:pd.DataFrame = pd.DataFrame()
        signatures_donor_indels:pd.DataFrame = pd.DataFrame()
        donor_dnp:pd.DataFrame = pd.DataFrame()
        donor_tnp:pd.DataFrame = pd.DataFrame()
        for signature, count in row_features.items():
            ## Find the signature where the difference between 'total' and this donor's total number of mutations is minimized
            if signature.startswith("SBS") and sbs is not None:
                sbs_signature:pd.DataFrame = sbs[sbs['signature'] == signature]
                idx:int = (sbs_signature['total'] - total).abs().idxmin()
                selected_sbs:pd.DataFrame = sbs_signature.loc[idx].to_frame().T
                selected_sbs['total'] = count
                signatures_donor_sbs = pd.concat([signatures_donor_sbs, selected_sbs], ignore_index=True)
                sbs = sbs.drop(idx).reset_index(drop=True)
            elif signature.startswith("ID") and indels is not None:
                indels_signature:pd.DataFrame = indels[indels['signature'] == signature]
                idx:int = (indels_signature['total'] - total).abs().idxmin()
                selected_indels:pd.DataFrame = indels_signature.loc[idx].to_frame().T
                selected_indels['total'] = count
                signatures_donor_indels = pd.concat([signatures_donor_indels, selected_indels], ignore_index=True)
                indels = indels.drop(idx).reset_index(drop=True)
            elif signature == 'DNP':
                dnp_list:list[dict] = []
                while len(dnp_list) != count:
                    dnp_ref:str = random.choice([f"{n1}{n2}" for n1, n2 in itertools.product(nucleotides, repeat=2)])
                    n1_alt_list:list[str] = [nt for nt in nucleotides if nt != dnp_ref[0]]
                    n2_alt_list:list[str] = [nt for nt in nucleotides if nt != dnp_ref[1]]
                    dnp_alt:str = random.choice([f"{n1}{n2}" for n1, n2 in itertools.product(n1_alt_list, n2_alt_list)])
                    dnp_list.append({'signature':'DNP', 'contexts':'DNP', 'ref':dnp_ref, 'alt':dnp_alt})
                donor_dnp = pd.DataFrame(dnp_list)
            elif signature == 'TNP':
                tnp_list:list[dict] = []
                while len(tnp_list) != count:
                    tnp_ref:str = random.choice([f"{n1}{n2}{n3}" for n1, n2, n3 in itertools.product(nucleotides, repeat=3)])
                    n1_alt_list:list[str] = [nt for nt in nucleotides if nt != tnp_ref[0]]
                    n2_alt_list:list[str] = [nt for nt in nucleotides if nt != tnp_ref[1]]
                    n3_alt_list:list[str] = [nt for nt in nucleotides if nt != tnp_ref[2]]
                    tnp_alt:str = random.choice([f"{n1}{n2}{n3}" for n1, n2, n3 in itertools.product(n1_alt_list, n2_alt_list, n3_alt_list)])
                    tnp_list.append({'signature':'TNP', 'contexts':'TNP', 'ref':tnp_ref, 'alt':tnp_alt})
                donor_tnp = pd.DataFrame(tnp_list)

        if sbs is not None and not signatures_donor_sbs.empty:
            signatures_donor_sbs = process_mutations(signatures_donor_sbs, mut_type='sbs')
        if indels is not None and not signatures_donor_indels.empty:
            signatures_donor_indels = process_mutations(signatures_donor_indels, mut_type='id')

        signatures_dict[donor_id] = pd.concat([signatures_donor_sbs, signatures_donor_indels, donor_dnp, donor_tnp], ignore_index=True)

    return signatures_dict

def simulate_genomic_profile(tumor_list_f:tuple[str, ...], counts_total_f:pd.Series, sex_f:list[str]) -> pd.DataFrame:

    """
    Function to simulate the genomic pattern profiles for each donor
    """
    
    Y_cols:list[str] = ["[3.036e+09,3.037e+09)","[3.038e+09,3.039e+09)","[3.039e+09,3.04e+09)","[3.04e+09,3.041e+09)","[3.041e+09,3.042e+09)","[3.042e+09,3.043e+09)","[3.043e+09,3.044e+09)","[3.044e+09,3.045e+09)","[3.045e+09,3.046e+09)","[3.046e+09,3.047e+09)","[3.049e+09,3.05e+09)","[3.05e+09,3.051e+09)","[3.051e+09,3.052e+09)","[3.052e+09,3.053e+09)","[3.053e+09,3.054e+09)","[3.054e+09,3.055e+09)","[3.055e+09,3.056e+09)","[3.056e+09,3.057e+09)","[3.057e+09,3.058e+09)","[3.058e+09,3.059e+09)","[3.059e+09,3.06e+09)","[3.06e+09,3.061e+09)","[3.061e+09,3.062e+09)","[3.062e+09,3.063e+09)","[3.063e+09,3.064e+09)","[3.064e+09,3.065e+09)","[3.065e+09,3.066e+09)","[3.095e+09,3.096e+09]"]
    X_cols:list[str] = ["[2.881e+09,2.882e+09)","[2.882e+09,2.883e+09)","[2.883e+09,2.884e+09)","[2.884e+09,2.885e+09)","[2.885e+09,2.886e+09)","[2.886e+09,2.887e+09)","[2.887e+09,2.888e+09)","[2.888e+09,2.889e+09)","[2.889e+09,2.89e+09)","[2.89e+09,2.891e+09)","[2.891e+09,2.892e+09)","[2.892e+09,2.893e+09)","[2.893e+09,2.894e+09)","[2.894e+09,2.895e+09)","[2.895e+09,2.896e+09)","[2.896e+09,2.897e+09)","[2.897e+09,2.898e+09)","[2.898e+09,2.899e+09)","[2.899e+09,2.9e+09)","[2.9e+09,2.901e+09)","[2.901e+09,2.902e+09)","[2.902e+09,2.903e+09)","[2.903e+09,2.904e+09)","[2.904e+09,2.905e+09)","[2.905e+09,2.906e+09)","[2.906e+09,2.907e+09)","[2.907e+09,2.908e+09)","[2.908e+09,2.909e+09)","[2.909e+09,2.91e+09)","[2.91e+09,2.911e+09)","[2.911e+09,2.912e+09)","[2.912e+09,2.913e+09)","[2.913e+09,2.914e+09)","[2.914e+09,2.915e+09)","[2.915e+09,2.916e+09)","[2.916e+09,2.917e+09)","[2.917e+09,2.918e+09)","[2.918e+09,2.919e+09)","[2.919e+09,2.92e+09)","[2.92e+09,2.921e+09)","[2.921e+09,2.922e+09)","[2.922e+09,2.923e+09)","[2.923e+09,2.924e+09)","[2.924e+09,2.925e+09)","[2.925e+09,2.926e+09)","[2.926e+09,2.927e+09)","[2.927e+09,2.928e+09)","[2.928e+09,2.929e+09)","[2.929e+09,2.93e+09)","[2.93e+09,2.931e+09)","[2.931e+09,2.932e+09)","[2.932e+09,2.933e+09)","[2.933e+09,2.934e+09)","[2.934e+09,2.935e+09)","[2.935e+09,2.936e+09)","[2.936e+09,2.937e+09)","[2.937e+09,2.938e+09)","[2.938e+09,2.939e+09)","[2.939e+09,2.94e+09)","[2.942e+09,2.943e+09)","[2.943e+09,2.944e+09)","[2.944e+09,2.945e+09)","[2.945e+09,2.946e+09)","[2.946e+09,2.947e+09)","[2.947e+09,2.948e+09)","[2.948e+09,2.949e+09)","[2.949e+09,2.95e+09)","[2.95e+09,2.951e+09)","[2.951e+09,2.952e+09)","[2.952e+09,2.953e+09)","[2.953e+09,2.954e+09)","[2.954e+09,2.955e+09)","[2.955e+09,2.956e+09)","[2.956e+09,2.957e+09)","[2.957e+09,2.958e+09)","[2.958e+09,2.959e+09)","[2.959e+09,2.96e+09)","[2.96e+09,2.961e+09)","[2.961e+09,2.962e+09)","[2.962e+09,2.963e+09)","[2.963e+09,2.964e+09)","[2.964e+09,2.965e+09)","[2.965e+09,2.966e+09)","[2.966e+09,2.967e+09)","[2.967e+09,2.968e+09)","[2.968e+09,2.969e+09)","[2.969e+09,2.97e+09)","[2.97e+09,2.971e+09)","[2.971e+09,2.972e+09)","[2.972e+09,2.973e+09)","[2.973e+09,2.974e+09)","[2.974e+09,2.975e+09)","[2.975e+09,2.976e+09)","[2.976e+09,2.977e+09)","[2.977e+09,2.978e+09)","[2.978e+09,2.979e+09)","[2.979e+09,2.98e+09)","[2.98e+09,2.981e+09)","[2.981e+09,2.982e+09)","[2.982e+09,2.983e+09)","[2.983e+09,2.984e+09)","[2.984e+09,2.985e+09)","[2.985e+09,2.986e+09)","[2.986e+09,2.987e+09)","[2.987e+09,2.988e+09)","[2.988e+09,2.989e+09)","[2.989e+09,2.99e+09)","[2.99e+09,2.991e+09)","[2.991e+09,2.992e+09)","[2.992e+09,2.993e+09)","[2.993e+09,2.994e+09)","[2.994e+09,2.995e+09)","[2.995e+09,2.996e+09)","[2.996e+09,2.997e+09)","[2.997e+09,2.998e+09)","[2.998e+09,2.999e+09)","[2.999e+09,3e+09)","[3e+09,3.001e+09)","[3.001e+09,3.002e+09)","[3.002e+09,3.003e+09)","[3.003e+09,3.004e+09)","[3.004e+09,3.005e+09)","[3.005e+09,3.006e+09)","[3.006e+09,3.007e+09)","[3.007e+09,3.008e+09)","[3.008e+09,3.009e+09)","[3.009e+09,3.01e+09)","[3.01e+09,3.011e+09)","[3.011e+09,3.012e+09)","[3.012e+09,3.013e+09)","[3.013e+09,3.014e+09)","[3.014e+09,3.015e+09)","[3.015e+09,3.016e+09)","[3.016e+09,3.017e+09)","[3.017e+09,3.018e+09)","[3.018e+09,3.019e+09)","[3.019e+09,3.02e+09)","[3.02e+09,3.021e+09)","[3.021e+09,3.022e+09)","[3.022e+09,3.023e+09)","[3.023e+09,3.024e+09)","[3.024e+09,3.025e+09)","[3.025e+09,3.026e+09)","[3.026e+09,3.027e+09)","[3.027e+09,3.028e+09)","[3.028e+09,3.029e+09)","[3.029e+09,3.03e+09)","[3.03e+09,3.031e+09)","[3.031e+09,3.032e+09)","[3.032e+09,3.033e+09)","[3.033e+09,3.034e+09)","[3.034e+09,3.035e+09)","[3.035e+09,3.036e+09)"]

    def assign_sex_to_profile(genomic_profiles_f:pd.DataFrame, sim_tumors_f:list[str], real_tumors_f:tuple[str], real_sex_f:list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        
        """
        Function to adapt the genomic profile based on the sex of the donor
        """
        
        # Assign F or M sex based on the simulated genomic profile
        expected_sex:pd.DataFrame = pd.DataFrame({'Tumor':real_tumors_f, 'sex':real_sex_f})
        target_sex_counts:pd.DataFrame = (expected_sex.value_counts(["Tumor", "sex"]).reset_index(name="n"))
        assigned_sex:pd.DataFrame = (genomic_profiles_f[Y_cols]
                                    .assign(id=lambda df: range(0, len(df)))
                                    .melt(id_vars="id", var_name="window", value_name="perc")
                                    .groupby("id", as_index=False)
                                    .agg(perc=("perc", "mean")))
        assigned_sex['Tumor'] = sim_tumors_f
        sampled_sex_donors:pd.DataFrame = pd.DataFrame()
        for tumor, counts in target_sex_counts.groupby("Tumor"):
            tumor_df:pd.DataFrame = assigned_sex.loc[assigned_sex["Tumor"] == tumor].sort_values("perc")
            try:
                n_f:int = counts.loc[counts["sex"] == "F", "n"].item()
            except ValueError:
                n_f:int = 0
            try:
                n_m:int = counts.loc[counts["sex"] == "M", "n"].item()
            except ValueError:
                n_m:int = 0
                
            assigned_female:pd.DataFrame = tumor_df.nsmallest(n_f, "perc")
            assigned_female['key'] = assigned_female['Tumor'] + "_F"
            assigned_male:pd.DataFrame = tumor_df.nlargest(n_m, "perc")
            assigned_male['key'] = assigned_male['Tumor'] + "_M"
            sampled_sex_donors = pd.concat([sampled_sex_donors, assigned_female, assigned_male], ignore_index=True)

        assigned_ids:list[int] = []
        for _,row in expected_sex.iterrows():
            key:str = f"{row['Tumor']}_{row['sex']}"
            matched_id:pd.Series = sampled_sex_donors.loc[sampled_sex_donors['key'] == key, 'id'].head(n=1)
            assigned_ids.append(matched_id.iloc[0])
            sampled_sex_donors = sampled_sex_donors.drop(matched_id.index)

        return (genomic_profiles_f.iloc[assigned_ids].reset_index(drop=True), expected_sex)
    
    def update_sexual_chrom_usage(genomic_profiles_f: pd.DataFrame, exp_genomic_profiles_f: pd.DataFrame, tumor_sex_label_f: pd.DataFrame, sex_ranks_f: pd.DataFrame, X_cols: list[str], Y_cols: list[str]) -> pd.DataFrame:
        
        """
        Adjust mutation counts per donor so that X/Y usage falls within expected rank intervals.
        """

        def parse_ranks_apply(rank_str:str) -> list[tuple[float, float]]:
            return [tuple(map(float, r.strip("[]").split(","))) for r in rank_str.split(";")]

        def find_or_sample_interval(value:float, intervals:list[tuple[float, float]]) -> tuple[float, float]:
            for low, high in intervals:
                if low <= value <= high:
                    return low, high
            return random.choice(intervals)

        def shift_mutations(idx:int, cols:list[str], n_muts:int, sign:int):
            
            """
            Helper to safely Add (+1) or Subtract (-1) `n_muts` from a specific set of columns.
            Mutations are added following the expected probabilities and removed at random among the existing ones.
            """
            
            if n_muts <= 0: 
                return
                
            current_profile:np.ndarray = profiles.loc[idx, cols].to_numpy(dtype=np.int64)

            if sign == 1:  # ADDING mutations
                # Sample the new mutations weighted by the expected probabilities
                weights:np.ndarray = exp_genomic_profiles_f.loc[idx, cols].to_numpy(dtype=np.float64)
                p:np.ndarray = weights / weights.sum() if weights.sum() > 0 else np.full(len(cols), 1 / len(cols))
                current_profile += rng.multinomial(n_muts, p)

            else:  # SUBTRACTING mutations (sign == -1)
                # Remove mutations at random among the existing ones (higher counts = more likely to lose one)
                n_muts = min(n_muts, int(current_profile.sum()))
                current_profile -= rng.multivariate_hypergeometric(current_profile, n_muts)

            # Apply changes back to main dataframe
            profiles.loc[idx, cols] = current_profile

        def extra_adjustment_apply(row:pd.Series) -> pd.Series:

            """
            In very rare cases where only a very small amount of mutations are generated, there might be regions with -1 mutations.
            This function is to fix those regions in a very simple way.
            """

            pos_to_rm:int = abs(row[row < 0].sum())
            if pos_to_rm > 0:
                cols:pd.Index = row.sample(frac=1).nlargest(pos_to_rm).index
                row[cols] -= 1
                row[row < 0] = 0
                return row
            else:
                return row
            
        rng:np.random.Generator = np.random.default_rng()
        autosomal_cols = [c for c in genomic_profiles_f.columns if c not in X_cols + Y_cols]
        
        sex_ranks_f["parsed_ranks"] = sex_ranks_f["ranks"].apply(parse_ranks_apply)
        rank_dict = sex_ranks_f.set_index("label")["parsed_ranks"].to_dict()

        profiles = genomic_profiles_f.copy()
        for idx, row in profiles.iterrows():
            tumor:str = tumor_sex_label_f.loc[idx, "Tumor"]
            if tumor in ['Lymph-MCLL', 'Lymph-UCLL']:
                tumor = 'Lymph-CLL'
            sex:str = tumor_sex_label_f.loc[idx, "sex"]
            
            label_x:str = f"{tumor}_X{sex}"
            label_y:str = f"{tumor}_Y{sex}"
            total:int = int(row.sum())

            # --- Chromosome X ---
            obs_x_mut:int = int(row[X_cols].sum())
            obs_x_freq:float = obs_x_mut / total * 100 if total > 0 else 0
            low_x, high_x = find_or_sample_interval(obs_x_freq, rank_dict.get(label_x, [(0,0)]))

            if not (low_x <= obs_x_freq <= high_x):
                # Safe interval float generation
                exp_x_freq = low_x if low_x == high_x else np.random.uniform(low_x, high_x)
                exp_x_mut:int = int(np.round(exp_x_freq * total / 100))
                dif_x_mut:int = obs_x_mut - exp_x_mut

                if dif_x_mut > 0: # Too many X -> subtract from X, add to Auto
                    shift_mutations(idx, X_cols, abs(dif_x_mut), sign=-1)
                    shift_mutations(idx, autosomal_cols, abs(dif_x_mut), sign=1)
                elif dif_x_mut < 0: # Too few X -> add to X, subtract from Auto
                    shift_mutations(idx, X_cols, abs(dif_x_mut), sign=1)
                    shift_mutations(idx, autosomal_cols, abs(dif_x_mut), sign=-1)

            # --- Chromosome Y ---
            # Update row to reflect X changes before checking Y (optional but slightly more accurate)
            obs_y_mut:int = int(profiles.loc[idx, Y_cols].sum())
            obs_y_freq:float = obs_y_mut / total * 100 if total > 0 else 0
            low_y, high_y = find_or_sample_interval(obs_y_freq, rank_dict[label_y]) if label_y in rank_dict else (0, 0)

            if not (low_y <= obs_y_freq <= high_y):
                # Safe interval float generation
                exp_y_freq = low_y if low_y == high_y else np.random.uniform(low_y, high_y)
                exp_y_mut:int = int(np.round(exp_y_freq * total / 100))
                dif_y_mut:int = obs_y_mut - exp_y_mut

                if dif_y_mut > 0: # Too many Y -> subtract from Y, add to Auto
                    shift_mutations(idx, Y_cols, abs(dif_y_mut), sign=-1)
                    shift_mutations(idx, autosomal_cols, abs(dif_y_mut), sign=1)
                elif dif_y_mut < 0: # Too few Y -> add to Y, subtract from Auto
                    shift_mutations(idx, Y_cols, abs(dif_y_mut), sign=1)
                    shift_mutations(idx, autosomal_cols, abs(dif_y_mut), sign=-1)

        profiles = profiles.apply(extra_adjustment_apply, axis=1)            
        return profiles

    # Generate latent profile
    latent_profiles:pd.DataFrame = calo_forest_generation('/oncoGAN/trained_models/positional_pattern', tumor_list_f*5)
    latent_profiles_tumors:list[str] = latent_profiles.pop('Tumor').tolist()

    # Reconstruct the profile
    raw_genomic_profiles:pd.DataFrame = dae_reconstruction(latent_profiles, 'genomic_profile')

    # Assign sex based on the genomic profile
    raw_genomic_profiles, tumor_sex_label = assign_sex_to_profile(raw_genomic_profiles, latent_profiles_tumors, tumor_list_f, sex_f)

    # Clean the output (normalize the row to sum 1)
    raw_genomic_profiles = raw_genomic_profiles.clip(lower=0).astype(np.float64)
    prop_genomic_profiles:pd.DataFrame = raw_genomic_profiles.div(raw_genomic_profiles.sum(axis=1), axis=0)

    # Expected number of mutations per region
    exp_genomic_profiles:pd.DataFrame = prop_genomic_profiles.multiply(counts_total_f, axis=0)

    # Get numbers instead of percentages
    ## The DAE returns the expected (smooth) profile of each donor. Sampling the mutations from it,
    ## instead of rounding it, restores the donor-to-donor variability of the real profiles
    rng:np.random.Generator = np.random.default_rng()
    genomic_profiles:pd.DataFrame = pd.DataFrame(
        np.stack([rng.multinomial(int(total), prop) for total, prop in zip(counts_total_f, prop_genomic_profiles.to_numpy())]),
        index=prop_genomic_profiles.index, columns=prop_genomic_profiles.columns)
    
    # Update sexual chromosomes usage
    tumor_sex_df:pd.DataFrame = pd.read_csv('/oncoGAN/trained_models/xy_usage_ranks.txt', sep='\t')
    genomic_profiles = update_sexual_chrom_usage(genomic_profiles, exp_genomic_profiles, tumor_sex_label, tumor_sex_df, X_cols, Y_cols)
    
    return genomic_profiles

def simulate_driver_profile(tumor_list_f:tuple[str, ...]) -> pd.DataFrame:

    """
    Function to simulate the driver profiles for each donor
    """

    # Simulate the driver profile
    driver_profiles:pd.DataFrame = calo_forest_generation('/oncoGAN/trained_models/driver_profile', tumor_list_f)
    driver_profiles = driver_profiles.drop(columns=['Tumor'])

    # Get numbers instead of percentages
    driver_profiles = driver_profiles.round(0).astype(int)

    return driver_profiles

def simulate_vaf_rank(tumor_list_f:tuple[str, ...]) -> tuple[str, ...]:

    """
    Function to simulate the VAF range for each donor
    """

    rank_file:pd.DataFrame = pd.read_csv("/oncoGAN/trained_models/donor_vaf_rank.tsv", sep='\t') 

    donor_vafs:list[str] = []
    for tumor in tumor_list_f:
        if tumor in ["Lymph-MCLL", "Lymph-UCLL"]:
            tumor = "Lymph-CLL"
        rank_file_i:pd.DataFrame = rank_file.loc[rank_file["tumor"] == tumor]
        vaf:str = random.choices(rank_file_i.columns[1:], weights=rank_file_i.values[0][1:],k=1)[0]
        donor_vafs.append(vaf)

    return tuple(donor_vafs)

def simulate_mut_vafs(tumor_list_f:tuple[str, ...], vaf_ranks_list:tuple[str, ...], counts_total_f:pd.Series, nit_list_f:tuple[float, ...]) -> dict: 

    """
    A function to simulate the VAF of each mutation
    """
    
    def vaf_rank2float(case_mut_vafs_f:list[str]) -> list[float]:

        """
        Convert the VAF rank to a float value
        """

        vaf_ranges:np.ndarray = np.array([re.sub(r'[\[\)\]]', '', vaf).split(',') for vaf in case_mut_vafs_f], dtype=float).reshape(-1, 2)
        final_vaf_list:list = np.round(np.random.uniform(vaf_ranges[:,0], vaf_ranges[:,1]), 2).tolist()

        return(final_vaf_list)

    prop_vaf_file:pd.DataFrame = pd.read_csv(f"/oncoGAN/trained_models/mutation_vaf_rank.tsv", sep='\t')
    mut_vafs:dict = {}
    for idx, (tumor, vaf_rank, n) in enumerate(zip(tumor_list_f, vaf_ranks_list, counts_total_f)):
        if tumor in ["Lymph-MCLL", "Lymph-UCLL"]:
            tumor = "Lymph-CLL"
        case_prop_vaf_file:pd.DataFrame = prop_vaf_file.loc[prop_vaf_file["tumor"]==tumor, ['vaf_range', vaf_rank]]
        case_mut_vafs:list[str] = random.choices(list(case_prop_vaf_file['vaf_range']), weights=list(case_prop_vaf_file[vaf_rank]), k=int(n))
        case_mut_vafs_float:list[float] = vaf_rank2float(case_mut_vafs)
        case_mut_vafs_float_nit:list[float] = [vaf*(1-nit_list_f[idx]) for vaf in case_mut_vafs_float]
        mut_vafs[idx] = case_mut_vafs_float_nit
    
    return(mut_vafs)

########################
# Complete simulations #
########################

def process_chunk(chunk_data:tuple[pd.DataFrame, np.ndarray, np.ndarray], refGenome:str, n_attempt:int) -> pd.DataFrame:
    
    """
    Function to use multi-threading for finding the correct position within simulated positions and their sequences
    """

    def get_sequence(chromosomes_f:np.ndarray, positions_f:np.ndarray, fasta:Fasta, window:int=5000) -> list[str]:
        
        """
        Function to get a DNA sequence around each position
        """

        # Update chrom variable
        chrom_prefix:bool = 'chr1' in fasta.keys()
        if chrom_prefix:
            chromosomes_f = np.char.add("chr", chromosomes_f)
        
        # Define the window
        chrom_sizes:dict = {chrom: len(fasta[chrom]) for chrom in fasta.keys()}
        positions_end:list[int] = []
        for chrom, pos in zip(chromosomes_f, positions_f):
            if pos + window > chrom_sizes[chrom]:
                positions_end.append(chrom_sizes[chrom])
            else:
                positions_end.append(pos + window)

        sequences:list[str] = [fasta[c][s:e].seq for c, s, e in zip(chromosomes_f, positions_f, positions_end)]
        return sequences

    def match_pos2ctx(signatures_f:pd.DataFrame, chromosomes_f:np.ndarray, positions_f:np.ndarray, sequences_f:list) -> pd.DataFrame:

        """
        Function to assign a position to each mutation
        """

        def create_indels_pattern(ref_f:str, alt_f:str, context_f:str) -> tuple[str, int|None]:

            """
            Function to manually create indel patterns. The patterns to be used are located in the ref and alt columns. However, to avoid creating more microhomology than needs to be simulated, we generate all possible contexts that break the extra microhomology
            """

            nucleotides:list[str] = ['A', 'C', 'G', 'T']

            # Exclude the first base from N
            if ':M:' in context_f:
                ref1,ref2 = ref_f.split('|')
                context_length:int = int(alt_f) # Microhomology length
                size:int|None = len(ref1)-int(context_length)
                nt_options1_1:str = ''.join([nt for nt in nucleotides if nt != ref1[-(context_length+1)]])
                nt_options1_2:str = ''.join([nt for nt in nucleotides if nt != ref1[context_length]])
                nt_options2_1:str = ''.join([nt for nt in nucleotides if nt != ref2[-(context_length+1)]])
                nt_options2_2:str = ''.join([nt for nt in nucleotides if nt != ref2[context_length]])
                pattern:list[str] = [f"[{nt_options1_1}]{ref1}[{nt_options1_2}]", f"[{nt_options2_1}]{ref2}[{nt_options2_2}]"]
            else:
                if ref_f != "":
                    nt_options:str = ''.join([nt for nt in nucleotides if nt != ref_f[0]])
                else:
                    nt_options:str = ''.join([nt for nt in nucleotides if nt != alt_f[0]])
                # All combinations: N1 + ref + N2
                pattern:list[str] = [f"[{nt_options}]{ref_f}[{nt_options}]"]
                size:int|None = None

            return ("|".join(pattern), size)

        def find_long_indel(context_f:str, length:int, sequence_f:str) -> tuple[int, str, str]|None:

            """
            Function to place an indel of the 5+ classes (5 or more bases) in the sequence. The deleted or repeated sequence is taken from the reference genome, so long indels can be placed too.
            Returns the index of the first (anchor) base, and the reference and alternative alleles
            """

            def count_copies(unit:str, start:int) -> int:

                """
                Function to count how many consecutive copies of the unit there are from the start position
                """

                n:int = 0
                while sequence_f[start + n*len(unit):start + (n+1)*len(unit)] == unit:
                    n += 1
                return n

            _, indel_type, base, context_length = context_f.split(':')
            context_length:int = int(context_length) # Repeats or microhomology length, where 5 means 5 or more

            # Look for candidate positions (first base is the anchor and \1 the deleted or repeated sequence)
            if base == 'M':
                regex:str = rf"(?=[ACGT]([ACGT]{{{context_length}}})[ACGT]{{{length-context_length}}}\1)"
            elif indel_type == 'Del':
                regex:str = rf"(?=[ACGT]([ACGT]{{{length}}})\1{{{context_length}}})"
            elif context_length > 0:
                regex:str = rf"(?=[ACGT]([ACGT]{{{length}}})\1{{{context_length-1}}})"
            else:
                regex:str = rf"(?=[ACGT]{{{length+1}}})"
            anchors:list[int] = [m.start() for m in re.finditer(regex, sequence_f)]

            # Check the exact class of the candidates in random order
            for anchor in random.sample(anchors, len(anchors)):
                start:int = anchor + 1
                ref_base:str = sequence_f[anchor]
                if indel_type == 'Del':
                    unit:str = sequence_f[start:start+length]
                    copies:int = count_copies(unit, start+length)
                    microhomology:int = 0
                    while microhomology < length and sequence_f[start+length+microhomology:start+length+microhomology+1] == unit[microhomology]:
                        microhomology += 1
                    in_sequence:bool = start + length*(copies+2) <= len(sequence_f)
                else:
                    unit:str = sequence_f[start:start+length] if context_length > 0 else ''.join(random.choices(['A', 'C', 'G', 'T'], k=length))
                    copies:int = count_copies(unit, start)
                    microhomology:int = 0
                    in_sequence:bool = start + length*(copies+1) <= len(sequence_f)

                # The indel must be left aligned (it can't be moved to the left) and all the repeats inside the sequence
                if ref_base == unit[-1] or not in_sequence:
                    continue

                # Repeats (R) or microhomology (M) must match the class
                if base == 'R' and (copies == context_length or (context_length == 5 and copies >= 5)) and (copies > 0 or microhomology == 0):
                    if indel_type == 'Del':
                        return (anchor, ref_base + unit*(copies+1), ref_base + unit*copies)
                    else:
                        return (anchor, ref_base + unit*copies, ref_base + unit*(copies+1))
                elif base == 'M' and copies == 0 and (microhomology == context_length or (context_length == 5 and microhomology >= 5)):
                    return (anchor, ref_base + unit, ref_base)

            return None

        def find_context_in_sequence(signature_i:str, context_i:str, ref_i:str, alt_i:str, sequence_i:str) -> tuple[list[int], list[str]|None, int|None]:

            """
            Function to find the correct context in the DNA sequence
            """

            if signature_i.startswith("SBS"):
                indexes:list[int] = [m.start() for m in re.finditer(context_i, sequence_i)]
                return (indexes, None, None)

            elif signature_i.startswith("ID") and context_i.startswith("5:"):
                # The ref column contains the candidate indel lengths
                for length in ref_i.split(","):
                    long_indel:tuple[int, str, str]|None = find_long_indel(context_i, int(length), sequence_i)
                    if long_indel is not None:
                        return ([long_indel[0]], [long_indel[1:]], None)
                return ([], [], None)

            elif signature_i.startswith("ID"):
                refs:list[str] = ref_i.split(",")
                alts:list[str] = alt_i.split(",")

                for r, a in zip(refs, alts):
                    pattern, real_size = create_indels_pattern(r, a, context_i)
                    matches:list[tuple[int, str]] = [(m.start(), m.group()) for m in re.finditer(pattern, sequence_i)]
                    if matches:
                        indexes, patterns = zip(*matches)
                        return (indexes, patterns, real_size)
                return ([], [], None)

            elif signature_i in ("DNP", "TNP"):
                indexes:list[int] = [m.start() for m in re.finditer(ref_i, sequence_i)]
                return (indexes, None, None)

            else:
                return ([], None, None)

        class mutation_row_info(NamedTuple):
            signature:str
            contexts:str
            ref:str
            alt:str
            chrom:str|None
            pos:int|None
            updated_ref:str|None
            updated_alt:str|None

        def update_mutations(mut_i, position_i:int, ctx_indexes_i:list, indel_patterns_i:list|None, m_size_i:int|None) -> tuple[int|None, str|None, str|None]:

            """
            Function to update the mutation position, ref and alt based on the found context
            """

            mut_i:mutation_row_info

            if not ctx_indexes_i:
                return (None, None, None)

            index_choice:int = random.randrange(len(ctx_indexes_i))

            # INDELs of 5 or more bases (already in VCF format)
            if mut_i.contexts.startswith('5:') and indel_patterns_i is not None:
                m_pos:int = position_i + ctx_indexes_i[index_choice] + 1
                ref, alt = indel_patterns_i[index_choice]

            # Microhomology INDELs
            elif ':M:' in mut_i.contexts and indel_patterns_i is not None and m_size_i is not None:
                m_ref:str = indel_patterns_i[index_choice]

                m_option:int = int(not (mut_i.ref.split('|')[0] in m_ref))

                if m_option == 0:
                    m_context_length:int = len(m_ref) - m_size_i - 2 # Pattern: flanking base + deletion + microhomology + flanking base
                    m_pos:int = position_i + ctx_indexes_i[index_choice] + m_context_length + 1
                    ref:str = m_ref[m_context_length:m_context_length + m_size_i + 1]
                    alt:str = ref[0]
                else:
                    m_pos:int = position_i + ctx_indexes_i[index_choice] + len(m_ref) - ((int(m_size_i)+1)) 
                    ref:str = m_ref[-(int(m_size_i)+2):-1]
                    alt:str = ref[0]

            # INDELs
            elif mut_i.signature.startswith('ID') and indel_patterns_i is not None:
                m_pos:int = position_i + ctx_indexes_i[index_choice] + 1
                ref:str = indel_patterns_i[index_choice][:-1]

                if mut_i.alt == "":
                    alt:str = ref[0]
                else:
                    alt_list:list[str] = mut_i.alt.split(',')
                    ref_list:list[str] = mut_i.ref.split(',')
                    alt:str = ref[0] + alt_list[ref_list.index(ref[1:])]

            # SBSs
            elif mut_i.signature.startswith('SBS'):
                m_pos:int = position_i + ctx_indexes_i[index_choice] + 2
                ref:str = mut_i.ref
                alt:str = mut_i.alt

            # DNPs and TNPs
            elif mut_i.signature in ('DNP', 'TNP'):
                m_pos:int = position_i + ctx_indexes_i[index_choice] + 1
                ref:str = mut_i.ref
                alt:str = mut_i.alt

            else:
                return (None, None, None)

            return (m_pos, ref, alt)
        
        ctx_indexes, indel_patterns, real_m_size = zip(*[find_context_in_sequence(row.signature, row.contexts, row.ref, row.alt, seq) for row, seq in zip(signatures_f.itertuples(index=False), sequences_f)])
        updated_position, updated_ref, updated_alt = zip(*[update_mutations(row, pos, ctx_idxs, id_pat, id_m_size) for row, pos, ctx_idxs, id_pat, id_m_size in zip(signatures_f.itertuples(index=False), positions_f, ctx_indexes, indel_patterns, real_m_size)])
        
        updated_signatures:pd.DataFrame = signatures_f.copy()
        updated_signatures['chrom'] = chromosomes_f
        updated_signatures['pos'] = updated_position
        updated_signatures['updated_ref'] = updated_ref
        updated_signatures['updated_alt'] = updated_alt
        
        return updated_signatures
    
    fasta = Fasta(refGenome, sequence_always_upper=True)
    
    # Unpack the chunked data
    donor_df_chunk_f, chrom_chunk_f, pos_chunk_f = chunk_data

    # Extract a genomic sequence around each position
    if n_attempt >= 5:
        asgn_sequences_chunk:list[str] = get_sequence(chrom_chunk_f, pos_chunk_f, fasta, window=50000)
    else:    
        asgn_sequences_chunk:list[str] = get_sequence(chrom_chunk_f, pos_chunk_f, fasta)

    # Match the context with the position range
    tmp_donor_df_chunk:pd.DataFrame = match_pos2ctx(donor_df_chunk_f, chrom_chunk_f, pos_chunk_f, asgn_sequences_chunk)
    
    return tmp_donor_df_chunk
    
def select_driver_mutations(tumor_list_f:tuple[str, ...], driver_profile_f:pd.DataFrame, refGenome:str) -> dict:

    """
    Function to select the driver mutations based on the simulated driver profile"""

    driver_database:pd.DataFrame = pd.read_csv("/oncoGAN/trained_models/driver_profile/driver_mutations_database.csv", delimiter=',')

    # Indels are in MAF format ('-' as reference or alternative), so they are converted to VCF format using the previous base as anchor
    fasta = Fasta(refGenome, sequence_always_upper=True)
    chrom_prefix:str = 'chr' if 'chr1' in fasta.keys() else ''
    indels:pd.DataFrame = driver_database[(driver_database['ref'] == '-') | (driver_database['alt'] == '-')]
    for row in indels.itertuples():
        if row.ref == '-': # Insertion after 'start'
            anchor:str = fasta[f"{chrom_prefix}{row.chrom}"][row.start-1].seq
            driver_database.at[row.Index, 'ref'] = anchor
            driver_database.at[row.Index, 'alt'] = anchor + row.alt
        else: # Deletion starting at 'start'
            anchor:str = fasta[f"{chrom_prefix}{row.chrom}"][row.start-2].seq
            driver_database.at[row.Index, 'start'] = row.start - 1
            driver_database.at[row.Index, 'ref'] = anchor + row.ref
            driver_database.at[row.Index, 'alt'] = anchor

    # For each donor, get the simulated number of driver mutations from the real dataset
    driver_mutations:dict = {}
    for idx, tumor in enumerate(tumor_list_f):
        case_driver_profile:pd.Series = driver_profile_f.iloc[idx]
        case_driver_mutations:list[pd.DataFrame] = []
        for gene, n in case_driver_profile.items():
            if n <= 0:
                continue
            else:
                driver_muts:pd.DataFrame = driver_database.query("gene_id == @gene and tumor == @tumor")
                if driver_muts.shape[0] == 0:
                    continue
                else:
                    try: # In case we ask to simulate more mutations than the ones available in the database
                        case_driver_mutations.append(driver_muts.sample(n=n, replace=False))
                    except ValueError:
                        case_driver_mutations.append(driver_muts)
        if len(case_driver_mutations) > 0:
            driver_mutations[idx] = pd.concat(case_driver_mutations, ignore_index=True)
        else:
            driver_mutations[idx] = pd.DataFrame(columns=['chrom', 'start', 'mut', 'ref', 'alt', 'gene_id', 'tumor'])
    
    return driver_mutations

def assign_genomic_positions(signatures_f:pd.DataFrame, genomic_pattern_f:pd.Series, refGenome:str, cpus:int) -> pd.DataFrame:
    
    """
    Function to assign genomic positions to each mutation based on the genomic pattern
    """

    def parse_range_map(genomic_interval:str) -> tuple[int, int]:

        """
        Function to parse the range string
        """

        left, right = genomic_interval.strip("[]()").split(",")
        return int(float(left)), int(float(right))
    
    def assign_chromosome(positions_f:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        
        """
        Function to assigned the corresponding chromosome based on a continous position
        """
        
        chromosome_decode:np.array  = np.array(['1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16','17','18','19','20','21','22','X','Y'])
        position_decode:np.array  = np.array([0,249250621,492449994,690472424,881626700,1062541960,1233657027,1392795690,1539159712,1680373143,1815907890,1950914406,2084766301,2199936179,2307285719,2409817111,2500171864,2581367074,2659444322,2718573305,2781598825,2829728720,2881033286,3036303846])
        
        position_encode:np.array  = np.digitize(positions_f, position_decode, right=False)
        
        map_positions:np.ndarray = positions_f - np.take(position_decode, position_encode-1)
        map_chromosomes:np.ndarray = np.take(chromosome_decode, position_encode-1)
        
        return (map_chromosomes.astype(str), map_positions.astype(int))
    
    # Randomize the mutational signatures input
    signatures_f = signatures_f.sample(frac=1).reset_index(drop=True)

    # Initialize the output dataframe
    donor_df:pd.DataFrame = signatures_f.copy()
    donor_df["chrom"] = None
    donor_df["pos"] = None
    donor_df["updated_ref"] = None
    donor_df["updated_alt"] = None

    # Define a genomic position for each mutation
    rng = np.random.default_rng()
    position_ranges:np.ndarray = np.array(genomic_pattern_f.index.map(parse_range_map).tolist())
    position_ranges_expanded:np.ndarray = np.repeat(position_ranges, genomic_pattern_f.values, axis=0)

    while_round:int = 0
    n_missing:int = donor_df.shape[0]
    while n_missing > 0 and while_round < 15:
        mask:pd.Series = donor_df["updated_ref"].isna()
        missing_indices:pd.Index = donor_df[mask].index

        # Sample positions only for missing rows
        positions:np.ndarray = rng.integers(low=position_ranges_expanded[mask.to_numpy(), 0], high=position_ranges_expanded[mask.to_numpy(), 1])
        asgn_chromosomes, asgn_positions = assign_chromosome(positions)
        
        # Prepare multiprocessing
        masked_donor_df:pd.DataFrame = donor_df.loc[mask]
        if masked_donor_df.shape[0] >= cpus and cpus > 1:
            donor_df_chunks:list[pd.DataFrame] = np.array_split(masked_donor_df, cpus)
            chrom_chunks:list[np.ndarray] = np.array_split(asgn_chromosomes, cpus)
            pos_chunks:list[np.ndarray] = np.array_split(asgn_positions, cpus)

            # Create the list of arguments for the worker function
            chunked_args:list[tuple[pd.DataFrame, np.ndarray, np.ndarray]] = list(zip(donor_df_chunks, chrom_chunks, pos_chunks))
            pool_args:list[tuple[tuple[pd.DataFrame, np.ndarray, np.ndarray], str, int]] = [(arg, refGenome, while_round) for arg in chunked_args]

            # Multiprocessing
            with Pool(cpus) as pool:
                results:list[pd.DataFrame] = pool.starmap(process_chunk, pool_args)
            tmp_donor_df:pd.DataFrame = pd.concat(results)
        else:
            tmp_donor_df:pd.DataFrame = process_chunk((masked_donor_df, asgn_chromosomes, asgn_positions), refGenome, while_round)

        tmp_donor_df = tmp_donor_df.reindex(missing_indices)

        # Update only missing rows in the original DataFrame
        donor_df.loc[mask, tmp_donor_df.columns] = tmp_donor_df.values
        
        n_missing = donor_df["updated_ref"].isna().sum()
        while_round += 1

    donor_df = donor_df.dropna()
    donor_df['pos'] = donor_df['pos'].astype(int)
    return donor_df.reset_index(drop=True)

def pd2vcf(muts_f:pd.DataFrame, driver_muts_f:pd.DataFrame, vafs_f:list[float], prefix:str) -> pd.DataFrame:

    """
    Convert the pandas DataFrames into a VCF
    """

    def create_info_field(signatures_list_f:pd.DataFrame, driver_genes_f:pd.Series, vafs_f:list[float]) -> list[str]:
        
        """
        Function to create a VCF info field with more information
        """

        info:list[str] = []
        for row in signatures_list_f.itertuples():
            tmp_info:str = f"AF={vafs_f[row.Index]};MS={row.signature}"

            if 'SBS' in row.signature:
                tmp_info = f"{tmp_info};SBSCTX={row.contexts}"
            elif 'ID' in row.signature:
                tmp_info = f"{tmp_info};IDCTX={row.contexts}"

            if 'ID' in row.signature and len(row.updated_ref) != 1 and len(row.updated_alt) != 1 and 'Del:M' not in row.contexts:
                tmp_info = f"{tmp_info};HPR={row.updated_ref[1:]}"
            elif 'Del:M' in row.contexts:
                tmp_info = f"{tmp_info};MHR={row.updated_ref[1:]}"

            info.append(tmp_info)
        
        for idx, driver in driver_genes_f.items():
            info.append(f"AF={vafs_f[signatures_list_f.shape[0]+idx]};MS=driver_{driver}")

        return info

    def update_ref_alt_indels_apply(row:pd.Series) -> tuple[str, str]:
        
        """
        Apply function to update the reference and alternative alleles in the correct VCF format
        """

        indel_size:int = len(row['ALT']) - len(row['REF'])
        if (len(row['REF']) != 1 and len(row['ALT']) != 1) and indel_size != 0:
            if indel_size > 0: #INS
                ref:str = row['REF'][0]
                alt:str = row['ALT'][:indel_size+1]
            else: #DEL
                ref:str = row['REF'][:abs(indel_size)+1]
                alt:str = row['ALT'][0]
            return (ref, alt)
        else:
            return (row['REF'], row['ALT'])

    n_muts:int = muts_f.shape[0] + driver_muts_f.shape[0]
    vcf:pd.DataFrame = pd.DataFrame({
        '#CHROM': muts_f['chrom'].tolist() + driver_muts_f['chrom'].tolist(),
        'POS': muts_f['pos'].tolist() + driver_muts_f['start'].tolist(),
        'ID': [prefix] * n_muts,
        'REF': muts_f['updated_ref'].tolist() + driver_muts_f['ref'].tolist(),
        'ALT': muts_f['updated_alt'].tolist() + driver_muts_f['alt'].tolist(),
        'QUAL' : '.',
        'FILTER': '.',
        'INFO': create_info_field(muts_f, driver_muts_f['gene_id'], vafs_f[:n_muts+1])
    })

    # Update REF and ALT fields
    vcf[['REF', 'ALT']] = vcf.apply(update_ref_alt_indels_apply, axis=1, result_type="expand")

    # Sort the VCF
    vcf = vcf.sort_values(by=['#CHROM', 'POS'], key=lambda col: col.map(chrom2int)).reset_index(drop=True)

    # Filter out some random and very infrequent DNP, TNP and repeated SNPs
    vcf['keep'] = abs(vcf['POS'].diff()) > 2
    vcf = vcf[vcf['keep'].shift(-1, fill_value=True)]
    vcf = vcf.drop(columns=['keep']).reset_index(drop=True)

    # Create a unique ID for each mutation
    vcf['INFO'] = 'MUTID=' + vcf.index.astype(str) + ';' + vcf['INFO']

    return(vcf)

######################
# CNA-SV simulations #
######################

def add_inv_tra_events(cna_config:dict, n_inv:int, n_tra:int) -> dict:

    """
    Function to add inversions and translocations to a SimChA configuration as a new signature. They are copy number neutral events, so the expected number of CNA events doesn't change.
    Inversion sizes are bimodal in PCAWG, so they are split in large (>=100 kb, 47%) and small inversions, with the Frac parameter fitted to each group. Translocations exchange the ends of two contigs at random positions (no Frac)
    """

    if n_inv + n_tra == 0:
        return cna_config

    events:list[dict] = [{'Type': 'InternalInversion', 'Prob': n_inv * 0.47, 'Frac': 0.152},
                         {'Type': 'InternalInversion', 'Prob': n_inv * 0.53, 'Frac': 0.0034},
                         {'Type': 'Translocation', 'Prob': n_tra}]

    # The new signature has the same weight per event as the CNA signatures, and the total number of events increases accordingly
    n_cna:float = cna_config['SimParams']['RateMean']
    cna_prob:float = sum(signature['Prob'] for signature in cna_config['Signatures'])
    cna_config['Signatures'].append({'Name': 'InvTra', 'Prob': cna_prob * (n_inv + n_tra) / n_cna, 'Events': [event for event in events if event['Prob'] > 0]})
    cna_config['SimParams']['RateMean'] = n_cna + n_inv + n_tra

    return cna_config

def simulate_clone_tree(cna_config:dict, clone_structure:list[tuple[float, str|None]]|None=None) -> pd.DataFrame:

    """
    Function to simulate the clonal tree of a donor. C0 is the truncal clone (most recent common ancestor of all tumor cells) and the root of the tree,
    and each subclone descends from C0 or from a previous subclone (subclones appear in order: C1, C2...). For each clone it returns its parent and
    its CCF (cancer cell fraction, the fraction of tumor cells that descend from the clone).
    If clone_structure is given (--clones option or template), each subclone has the fraction of tumor cells that belong only to it at the end of the simulation
    (excluding its own subclones) and optionally its parent, and the rest of the cells belong to C0. Otherwise, the number of subclones and their CCFs are random
    """

    if clone_structure is None:
        # Number of subclones. Most PCAWG tumors have 1-2 detectable subclones (Dentro et al. 2021, Cell)
        n_subclones:int = random.choices([0, 1, 2, 3], weights=[0.05, 0.45, 0.35, 0.15])[0]

        # Truncal clone
        clones:list[dict] = [{'ID': 'C0', 'ParentID': 'C0', 'CCF': 1.0}]
        for clone_i in range(1, n_subclones + 1):
            # The parent must have enough free cells (its CCF minus the CCF of its current subclones)
            free_ccf:dict = {clone['ID']: clone['CCF'] - sum(c['CCF'] for c in clones if c['ParentID'] == clone['ID'] and c['ID'] != clone['ID']) for clone in clones}
            parents:list[str] = [clone_id for clone_id, free in free_ccf.items() if free >= 0.2]
            if not parents:
                break
            parent:str = random.choice(parents)
            # Subclones have a CCF of at least 0.1, so their mutations are detectable
            clones.append({'ID': f"C{clone_i}", 'ParentID': parent, 'CCF': round(random.uniform(0.1, 0.8 * free_ccf[parent]), 3)})
    else:
        # Each subclone descends from its parent, or from a random previous clone (C0 or a previous subclone) if it is not defined
        clones:list[dict] = [{'ID': 'C0', 'ParentID': 'C0'}]
        for clone_i, (_, parent) in enumerate(clone_structure, start=1):
            clones.append({'ID': f"C{clone_i}", 'ParentID': parent if parent is not None else random.choice([clone['ID'] for clone in clones])})
        # The CCF of a clone is its own fraction plus the CCF of its subclones (subclones always come after their parent)
        fractions:list[float] = [fraction for fraction, _ in clone_structure]
        fractions = [max(0.0, 1.0 - sum(fractions))] + fractions
        for clone_i in reversed(range(len(clones))):
            children_ccf:float = sum(clone['CCF'] for clone in clones[clone_i + 1:] if clone['ParentID'] == clones[clone_i]['ID'])
            clones[clone_i]['CCF'] = fractions[clone_i] + children_ccf
        for clone in clones:
            clone['CCF'] = round(clone['CCF'], 3)
    clone_tree:pd.DataFrame = pd.DataFrame(clones)

    return clone_tree[['ID', 'ParentID', 'CCF']]

def simulate_clone_timeline(clone_tree:pd.DataFrame, cna_config:dict) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Function to simulate when each subclone appears and how many events (mutations and CNA/SV events) happen in each part of the tree.
    The lineage of each clone is split in segments by the appearance of its subclones: the events of a segment are carried by the clone
    and by the subclones that appear after that segment (and their descendants). After a subclone appears, its parent keeps evolving
    and its new events are only carried by the parent and the next subclones. Segments are the branches of the SimChA tree. It returns:
        - clone_tree with the number of CNA/SV events (Distance) and the fraction of mutations (Share) of each clone (sum of its segments)
        - segments: Segment, Clone, ParentSegment, Start and End (global time), Clones (clones that carry its events), Share and Distance
    """

    clone_ids:list[str] = clone_tree['ID'].tolist()
    parent_of:dict = dict(zip(clone_tree['ID'], clone_tree['ParentID']))
    children_of:dict = {clone_id: [c for c in clone_ids if parent_of[c] == clone_id and c != clone_id] for clone_id in clone_ids}

    def descendants(clone_id:str) -> list[str]:
        return [d for child in children_of[clone_id] for d in [child] + descendants(child)]

    # Fraction of tumor cells that belong only to each clone (not to its subclones)
    fraction:dict = {clone.ID: clone.CCF - clone_tree.loc[clone_tree['ID'].isin(children_of[clone.ID]), 'CCF'].sum() for clone in clone_tree.itertuples()}

    # Time of appearance of each subclone. The truncal segment ends when C1 appears (time 0), the next subclones appear in order at random times, and the tumor is sampled at time 1
    appearance:dict = dict(zip(clone_ids[1:], [0.0] + sorted(random.uniform(0, 1) for _ in range(len(clone_ids) - 2))))

    segments:list[dict] = []
    for clone_id in clone_ids:
        children:list[str] = sorted(children_of[clone_id], key=lambda c: appearance[c])
        start:float = appearance.get(clone_id, 0.0)
        for k, end in enumerate([appearance[c] for c in children] + [1.0]):
            # The first segment of a subclone starts at the end of the parent segment where it appeared
            if k > 0:
                parent_segment:str = f"{clone_id}_{k-1}"
            elif clone_id == 'C0':
                parent_segment:str = 'N'
            else:
                parent_segment:str = f"{parent_of[clone_id]}_{sorted(children_of[parent_of[clone_id]], key=lambda c: appearance[c]).index(clone_id)}"
            carriers:list[str] = [clone_id] + [d for child in children[k:] for d in [child] + descendants(child)]
            segments.append({'Segment': f"{clone_id}_{k}", 'Clone': clone_id, 'ParentSegment': parent_segment, 'Start': start, 'End': end, 'Clones': carriers})
            start = end
    segments_df:pd.DataFrame = pd.DataFrame(segments)

    # Molecular clock: the number of events of a segment is proportional to its length. Segments only carried by clones without cells at the end (fraction 0) are not sampled
    weight:pd.Series = (segments_df['End'] - segments_df['Start']) * [sum(fraction[c] for c in carriers) > 0 for carriers in segments_df['Clones']]
    # The truncal segment (C0_0) has most of the mutations
    truncal_share:float = random.uniform(0.5, 0.9) if len(clone_ids) > 1 else 1.0
    if len(clone_ids) > 1:
        subclonal_length:float = weight[1:].sum()
        segments_df.loc[0, 'Start'] = -truncal_share / (1 - truncal_share) * subclonal_length
        weight[0] = -segments_df.loc[0, 'Start']
    segments_df['Share'] = weight / weight.sum()

    # Number of events, sampled as SimChA does in the repeats mode (Gamma distribution with the config mean and shape). Half of the donors use each approach:
    # - The truncal segment keeps the whole number and the subclonal events are added on top (clones have more events than the config)
    # - The whole number is split between the segments by their share (clones have about the same number of events as the config)
    rate_mean:float = cna_config['SimParams']['RateMean']
    rate_shape:float = cna_config['SimParams'].get('RateShape', 1.0)
    n_events:int = max(1, round(np.random.gamma(rate_shape, rate_mean / rate_shape)))
    n_truncal:int = n_events if random.random() < 0.5 else max(1, round(n_events * truncal_share))
    segments_df['Distance'] = (segments_df['Share'] / truncal_share * n_truncal).round().astype(int)
    segments_df.loc[0, 'Distance'] = n_truncal

    # Events and mutations of each clone
    clone_tree = clone_tree.copy()
    clone_tree['Distance'] = [int(segments_df.loc[segments_df['Clone'] == clone_id, 'Distance'].sum()) for clone_id in clone_ids]
    clone_tree['Share'] = [segments_df.loc[segments_df['Clone'] == clone_id, 'Share'].sum() for clone_id in clone_ids]

    return (clone_tree[['ID', 'ParentID', 'Distance', 'Share', 'CCF']], segments_df)

def parse_karyotype(karyotype:str) -> list[list[tuple[str, bool, str, int, int]]]:

    """
    Function to parse a SimChA karyotype (e.g. [[H1>chr1[0:100)~H2<chr3[50:80)];[...]]) into a list of contigs, each one a list of reference regions (haplotype, forward, chrom, start, end)
    """

    region_pattern:re.Pattern = re.compile(r'(H[12])([<>])(\w+)\[(\d+):(\d+)\)')
    return [[(hap, direction == '>', chrom, int(start), int(end)) for hap, direction, chrom, start, end in region_pattern.findall(contig)] for contig in karyotype[1:-1].split(';')]

def contig_to_reference(regions:list[tuple[str, bool, str, int, int]], pos:int) -> str:

    """
    Function to convert a position in a SimChA contig into its reference coordinate (haplotype:chrom:position). The break is between the bases pos and pos+1 (1-based) of the reference
    """

    contig_start:int = 0
    for hap, forward, chrom, start, end in regions:
        if pos <= contig_start + (end - start):
            offset:int = pos - contig_start
            return f"{hap}:{chrom}:{start + offset if forward else end - offset}"
        contig_start += end - start
    raise ValueError(f"Position {pos} is outside the contig")

def sv_breakpoints(events:pd.DataFrame, final_karyotypes:pd.DataFrame, simcha_tree:pd.DataFrame) -> pd.DataFrame:

    """
    Function to add the reference coordinates of the breakpoints of inversions and translocations (SimChA describes them with contig positions). The karyotype before each event is the one
    after the previous event of the same segment, or the final karyotype of the parent segment for the first event
    """

    parent:dict = dict(zip(simcha_tree['ID'], simcha_tree['ParentID']))
    final:dict = dict(zip(final_karyotypes['sample_id'], final_karyotypes['karyotype']))
    breakpoint_a:list[str] = []
    breakpoint_b:list[str] = []
    previous:dict = {}
    for event in events.itertuples():
        karyotype:list = parse_karyotype(previous.get(event.sample_id, final[parent[event.sample_id]]))
        info:dict = dict(x.split(':') for x in event.description.split(';') if ':' in x)
        if event.event_type == 'InternalInversion':
            regions:list = karyotype[int(info['contig'])]
            breakpoint_a.append(contig_to_reference(regions, int(info['start'])))
            breakpoint_b.append(contig_to_reference(regions, int(info['end'])))
        elif event.event_type == 'Translocation':
            regions_a:list = karyotype[int(info['contigA'])]
            regions_b:list = karyotype[int(info['contigB'])]
            # SimChA reverts the second contig before breaking it
            if info['invertedB'] == 'True':
                regions_b = [(hap, not forward, chrom, start, end) for hap, forward, chrom, start, end in reversed(regions_b)]
            breakpoint_a.append(contig_to_reference(regions_a, int(info['posA'])))
            breakpoint_b.append(contig_to_reference(regions_b, int(info['posB'])))
        else:
            breakpoint_a.append('.')
            breakpoint_b.append('.')
        previous[event.sample_id] = event.karyotype

    events = events.drop(columns=['karyotype'])
    events['breakpoint_a'] = breakpoint_a
    events['breakpoint_b'] = breakpoint_b
    return events

def simulate_cna_sv_profile(tumor_list_f:tuple[str, ...], sex_f:list[str], hg19:bool, prefix_list_f:tuple[str, ...], clone_list_f:tuple[list|None, ...], simcha_dir_list_f:tuple[str, ...]|None=None) -> tuple[dict, dict, dict, dict]:

    """
    Function to simulate the clonal tree, and the CNA and SV profiles of each clone for each donor based on SimChA tool (tree mode). The branches of the SimChA tree are the segments of the clone lineages.
    If simcha_dir_list_f is given, the SimChA inputs and results of each donor are saved in that directory
    """

    # Number of simple inversions and translocations per donor in PCAWG (pan-cancer, not enough data to do it by tumor type)
    inv_tra_counts:pd.DataFrame = pd.read_csv('/oncoGAN/trained_models/sv_inv_tra_counts.tsv', sep='\t')

    cna:dict = {}
    sv:dict = {}
    clones:dict = {}
    segments:dict = {}
    for idx, (tumor,sex) in enumerate(zip(tumor_list_f, sex_f)):
        # Create a temp directory to save SimChA results for each donor
        with tempfile.TemporaryDirectory(prefix=f"simcha{idx}_") as tmp_donor_results_dir:
            # Load base CNA model configuration
            tumor = "Lymph-CLL" if tumor in ["Lymph-MCLL", "Lymph-UCLL"] else tumor
            cna_model:str = random.choice(default_cna_tumors[tumor])
            cna_model = "main_config" if cna_model == "main" else f"spice_{cna_model}"
            with open(f'/oncoGAN/models/simcha/configs/{cna_model}.json', 'r') as f:
                cna_config:dict = json.load(f)
            
            # Update base CNA configuration (the seed is set before each SimChA run)
            cna_config['SimParams']['Assembly'] = 'hg19' if hg19 else 'hg38'
            cna_config['SimParams']['AutosomesOnly'] = False
            cna_config['SimParams']['Sex'] = 'Male' if sex == 'M' else 'Female'

            # Add inversions and translocations, using the counts of a random PCAWG donor
            donor_inv_tra:pd.Series = inv_tra_counts.sample(n=1).iloc[0]
            cna_config = add_inv_tra_events(cna_config, int(donor_inv_tra['n_inv']), int(donor_inv_tra['n_tra']))

            # Simulate the clonal tree and its timeline, and run SimChA in tree mode (each segment starts from the karyotype of the previous one). Try again with a new seed and tree if it fails
            for _ in range(5):
                cna_config['SimParams']['Seed'] = random.randint(0, 2**31 - 1)
                clone_tree:pd.DataFrame = simulate_clone_tree(cna_config, clone_list_f[idx])
                clone_tree, clone_segments = simulate_clone_timeline(clone_tree, cna_config)

                # Save the config and the tree in the temp directory
                cna_donor_config_json:str = f'{tmp_donor_results_dir}/simcha{idx}_config.json'
                with open(cna_donor_config_json, 'w') as f:
                    json.dump(cna_config, f)
                # SimChA simulates the children of the root from the germline karyotype (not from the root one), so the root of the SimChA tree is the normal genome (N, without events)
                simcha_tree:pd.DataFrame = clone_segments[['Segment', 'ParentSegment', 'Distance']].set_axis(['ID', 'ParentID', 'Distance'], axis=1)
                simcha_tree = pd.concat([pd.DataFrame([{'ID': 'N', 'ParentID': 'N', 'Distance': 0}]), simcha_tree], ignore_index=True)
                clone_tree_tsv:str = f'{tmp_donor_results_dir}/simcha{idx}_tree.tsv'
                simcha_tree.to_csv(clone_tree_tsv, sep='\t', index=False)

                # Run the CNA simulation in another environment (removing the results of a previous failed try)
                if os.path.exists(f'{tmp_donor_results_dir}/copynumbers.tsv'):
                    os.remove(f'{tmp_donor_results_dir}/copynumbers.tsv')
                command:Sequence[str] = ['/oncoGAN/models/simcha/publish/SimChA',
                                        '--root', '/oncoGAN/models/simcha/',
                                        '--config', f'{cna_donor_config_json}',
                                        '--tree', f'{clone_tree_tsv}',
                                        '--output', f'{tmp_donor_results_dir}',
                                        '-d', '-s', '-k']
                command_logs = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if command_logs.returncode == 0 and os.path.exists(f'{tmp_donor_results_dir}/copynumbers.tsv'):
                    break
            else:
                raise RuntimeError(f"SimChA failed for donor {prefix_list_f[idx]}: {(command_logs.stdout + command_logs.stderr)[-500:]}")

            # Save SimChA inputs (config and tree) and results
            if simcha_dir_list_f is not None:
                shutil.copytree(tmp_donor_results_dir, simcha_dir_list_f[idx], dirs_exist_ok=True)

            # Load results (SimChA sample_id is the segment). The final karyotype of each clone is the one of its last segment
            last_segment:dict = clone_segments.groupby('Clone')['Segment'].last().to_dict()
            donor_cna:pd.DataFrame = pd.read_csv(f'{tmp_donor_results_dir}/copynumbers.tsv', sep='\t').drop(columns=['n_snvs'])
            donor_cna = donor_cna[donor_cna['sample_id'].isin(last_segment.values())]
            donor_cna['sample_id'] = donor_cna['sample_id'].map({segment: clone_id for clone_id, segment in last_segment.items()})
            donor_cna = donor_cna.rename(columns={'sample_id': 'clone'})
            donor_cna.insert(0, 'sample_id', prefix_list_f[idx])
            donor_cna['tumor'] = tumor
            donor_cna = pd.concat([donor_cna.astype(object), global_cna_profile(donor_cna, clone_tree).astype(object)], ignore_index=True)
            # Each event is carried by the clones of its segment (the segment is only used to annotate the mutations, and it is not saved)
            donor_sv:pd.DataFrame = pd.read_csv(f'{tmp_donor_results_dir}/events.tsv', sep='\t')
            # Reference coordinates of the inversion and translocation breakpoints (the karyotype after each event is only used for this)
            donor_sv = sv_breakpoints(donor_sv, pd.read_csv(f'{tmp_donor_results_dir}/karyotypes.tsv', sep='\t'), simcha_tree)
            donor_sv = donor_sv.rename(columns={'sample_id': 'segment'})
            donor_sv.insert(0, 'clone', donor_sv['segment'].map(dict(zip(clone_segments['Segment'], clone_segments['Clones'].str.join(',')))))
            donor_sv.insert(0, 'sample_id', prefix_list_f[idx])
            # SimChA depth is only unique within a lineage (sibling clones share depths), so each event gets a unique ID
            donor_sv.insert(2, 'event_id', range(1, donor_sv.shape[0] + 1))
            clone_tree.insert(0, 'sample_id', prefix_list_f[idx])

            # Return CNA and SV profiles, and the clonal tree
            cna[idx] = donor_cna
            sv[idx] = donor_sv
            clones[idx] = clone_tree
            segments[idx] = clone_segments

    return (cna, sv, clones, segments)

def global_cna_profile(cna_f:pd.DataFrame, clone_tree:pd.DataFrame) -> pd.DataFrame:

    """
    Function to combine the copy number profile of each clone into a global one (clone 'global'), weighting each clone by its fraction of tumor cells (its CCF minus the CCF of its subclones)
    """

    # Fraction of tumor cells that belong to each clone and not to its subclones
    cell_fraction:dict = {clone.ID: clone.CCF - clone_tree.loc[(clone_tree['ParentID'] == clone.ID) & (clone_tree['ID'] != clone.ID), 'CCF'].sum() for clone in clone_tree.itertuples()}

    rows:list[dict] = []
    for chrom, chrom_cna in cna_f.groupby('chrom', sort=False):
        # Common segments of all the clones (a new segment starts wherever a clone has a breakpoint)
        starts:np.ndarray = np.unique(chrom_cna['start'].to_numpy(dtype=int))
        ends:np.ndarray = np.append(starts[1:] - 1, chrom_cna['end'].max())
        cn_a:np.ndarray = np.zeros(len(starts))
        cn_b:np.ndarray = np.zeros(len(starts))
        for clone_id, clone_cna in chrom_cna.groupby('clone'):
            clone_cna = clone_cna.sort_values('start')
            i:np.ndarray = np.searchsorted(clone_cna['start'].to_numpy(dtype=int), starts, side='right') - 1
            cn_a += cell_fraction[clone_id] * clone_cna['cn_a'].to_numpy(dtype=float)[i]
            cn_b += cell_fraction[clone_id] * clone_cna['cn_b'].to_numpy(dtype=float)[i]
        cn_a, cn_b = cn_a.round(3), cn_b.round(3)

        # Merge consecutive segments with the same copy number
        for k in range(len(starts)):
            if rows and rows[-1]['chrom'] == chrom and rows[-1]['cn_a'] == cn_a[k] and rows[-1]['cn_b'] == cn_b[k]:
                rows[-1]['end'] = ends[k]
            else:
                rows.append({'chrom': chrom, 'start': starts[k], 'end': ends[k], 'cn_a': cn_a[k], 'cn_b': cn_b[k]})

    global_cna:pd.DataFrame = pd.DataFrame(rows)
    global_cna.insert(0, 'clone', 'global')
    global_cna.insert(0, 'sample_id', cna_f['sample_id'].iloc[0])
    global_cna['tumor'] = cna_f['tumor'].iloc[0]
    return global_cna[cna_f.columns]

def update_vafs_cna(vcf_f:pd.DataFrame, events:pd.DataFrame, clone_tree:pd.DataFrame, segments:pd.DataFrame, nit_f:float, sex_f:str, hg19:bool, depth:int|None=None) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Function to assign each mutation to a segment of the clonal tree and compute its VAF regarding the CNA events and the clonal composition of the tumor.
    If depth is given, the AF is sampled from the reads (binomial noise) instead of using the expected value
    """

    # Assign each mutation to the segment (part of a clone lineage) where it appears. Driver mutations are truncal
    is_driver:pd.Series = vcf_f['INFO'].str.contains('MS=driver_')
    mut_segment:pd.Series = pd.Series(random.choices(segments['Segment'].tolist(), weights=segments['Share'].tolist(), k=vcf_f.shape[0]), index=vcf_f.index)
    mut_segment[is_driver] = segments['Segment'].iloc[0]
    segment_info:pd.DataFrame = segments.set_index('Segment')

    # Global timeline: each event happens at a random time within its segment (CNA events keep the SimChA order), and driver mutations happen first
    timeline:list[dict] = []
    for seg in segments.itertuples():
        seg_events:pd.DataFrame = events[events['segment'] == seg.Segment]
        for event_idx, time in zip(seg_events.index, sorted(random.uniform(seg.Start, seg.End) for _ in range(seg_events.shape[0]))):
            timeline.append({'time': time, 'event': 'cna', 'idx': event_idx, 'segment': seg.Segment})
        # Appearance of each subclone (start of its first segment)
        if seg.Clone != 'C0' and seg.Segment == f"{seg.Clone}_0":
            timeline.append({'time': seg.Start, 'event': 'clone', 'idx': seg.Clone, 'segment': seg.ParentSegment})
    for mut_id, segment in mut_segment.items():
        time:float = segment_info.loc[segment, 'Start'] if is_driver[mut_id] else random.uniform(segment_info.loc[segment, 'Start'], segment_info.loc[segment, 'End'])
        timeline.append({'time': time, 'event': 'mutation', 'idx': mut_id, 'segment': segment})
    timeline = sorted(timeline, key=lambda event: event['time'])

    # Genome of each segment: it starts from the final genome of the previous segment (or the germline genome for the truncal one)
    genomes:dict = {}
    def segment_genome(segment:str) -> TumorGenome:
        if segment not in genomes:
            parent_segment:str = segment_info.loc[segment, 'ParentSegment']
            if parent_segment == 'N':
                # The chromosome sizes must be the same ones used to simulate the CNAs
                genomes[segment] = TumorGenome(f"/oncoGAN/models/simcha/data/{'hg19' if hg19 else 'hg38'}/chromosomes.tsv", sex_f)
            else:
                genomes[segment] = copy.deepcopy(segment_genome(parent_segment))
        return genomes[segment]

    # Apply the events in order. A segment genome is created when its first event happens, after all the events of the previous segment
    history:list[dict] = []
    mut_positions:dict = vcf_f[['#CHROM', 'POS']].to_dict('index')
    for time_i, event in enumerate(timeline):
        if event['event'] == 'clone':
            parent:str = segment_info.loc[f"{event['idx']}_0", 'ParentSegment'].rsplit('_', 1)[0]
            history.append({'event_time': time_i, 'event': 'clone', 'event_id': event['idx'], 'clone': f"{parent}>{event['idx']}"})
            continue
        genome:TumorGenome = segment_genome(event['segment'])
        if event['event'] == 'cna':
            genome.apply_cna(events.loc[event['idx']])
            event_id:int = events.loc[event['idx'], 'event_id']
        else:
            genome.assign_mutation(event['idx'], mut_positions[event['idx']]['#CHROM'], int(mut_positions[event['idx']]['POS']))
            event_id:int = event['idx']
        history.append({'event_time': time_i, 'event': event['event'], 'event_id': event_id, 'clone': ','.join(segment_info.loc[event['segment'], 'Clones'])})
    history_df:pd.DataFrame = pd.DataFrame(history)

    # Final genome of each clone (its last segment)
    last_segment:dict = segments.groupby('Clone')['Segment'].last().to_dict()
    clone_genomes:dict = {clone_id: segment_genome(last_segment[clone_id]) for clone_id in clone_tree['ID']}

    # Fraction of tumor cells that belong to each clone and not to its subclones
    cell_fraction:dict = {clone.ID: clone.CCF - clone_tree.loc[(clone_tree['ParentID'] == clone.ID) & (clone_tree['ID'] != clone.ID), 'CCF'].sum() for clone in clone_tree.itertuples()}

    # Update VCF with new CNA and clone driven VAFs
    new_info_column:list[str] = []
    keep:list[bool] = []
    purity:float = 1.0 - nit_f
    for mut in vcf_f.itertuples():
        info_str:str = mut.INFO
        chrom:str = norm_chr(mut._1)

        # Normal cells have two copies of each chromosome, except the sex chromosomes in males
        normal_cn:int = 1 if sex_f == 'M' and chrom in ['X', 'Y'] else 2

        # Expected VAF: mutated copies divided by all the copies in the sample (normal cells and every tumor clone)
        mut_copies:float = 0.0
        tumor_copies:float = 0.0
        mut_ccf:float = 0.0
        for clone_id, genome in clone_genomes.items():
            cn_clone, alleles_clone = genome.annotate_mutation(mut.Index, chrom, int(mut.POS))
            mut_copies += cell_fraction[clone_id] * len(alleles_clone)
            tumor_copies += cell_fraction[clone_id] * cn_clone
            # Fraction of tumor cells that still carry the mutation (it can be lost in some subclones)
            mut_ccf += cell_fraction[clone_id] if alleles_clone else 0.0
        total_copies:float = normal_cn * nit_f + tumor_copies * purity
        m_vaf:float = mut_copies * purity / total_copies if total_copies > 0 else 0.0

        # Copy number and alleles in each clone that inherited the mutation ('.' if it was lost)
        clone_cn:list[str] = []
        clone_alleles:list[str] = []
        for clone_id in segment_info.loc[mut_segment[mut.Index], 'Clones']:
            cn_clone, alleles_clone = clone_genomes[clone_id].annotate_mutation(mut.Index, chrom, int(mut.POS))
            clone_cn.append(f"{clone_id}:{cn_clone}")
            clone_alleles.append(f"{clone_id}:{'|'.join(alleles_clone) if alleles_clone else '.'}")

        # Update INFO field in the VCF
        info_dict:dict = {}
        for item in info_str.split(';'):
            k, v = item.split('=')
            info_dict[k] = v
        if depth is None:
            info_dict['AF'] = str(round(m_vaf, 3))
        elif m_vaf > 0:
            # Sequencing noise: the number of reads covering the mutation and the reads with the mutated allele are sampled
            mut_depth:int = max(1, int(np.random.poisson(depth)))
            alt_reads:int = int(np.random.binomial(mut_depth, min(m_vaf, 1.0)))
            # At least one read supports each mutation, so the simulated number of mutations doesn't change
            info_dict['AF'] = str(round(max(1, alt_reads) / mut_depth, 3))
            info_dict['DP'] = str(mut_depth)
        info_dict['TA'] = ",".join(clone_cn)
        info_dict['AL'] = ",".join(clone_alleles)
        info_dict['CCF'] = str(round(mut_ccf, 3))
        
        new_info = []
        for k in ["MUTID", "AF", "DP", "TA", "AL", "CCF", "MS", "SBSCTX", "IDCTX", "HPR", "MHR"]: #Info tags
            if k in info_dict:
                new_info.append(f"{k}={info_dict[k]}")
        new_info_column.append(";".join(new_info))
        # Mutations lost in every clone (or with an undetectable VAF) are removed
        keep.append(round(m_vaf, 3) > 0)
    
    # Apply the newly built INFO column back to the VCF dataframe
    vcf_f['INFO'] = new_info_column
    vcf_f = vcf_f[keep]

    return (vcf_f, history_df)

def plot_cna(cna_f:str, output_f:str) -> None:

    """
    Function to plot the CNA profile of each donor
    """

    command:Sequence[str] = ['Rscript', '/oncoGAN/src/plot_CNA.R',
                             '--cna', cna_f,
                             '--output', output_f]
    plot_result = subprocess.run(command)

@click.group()
def cli():
    pass

@click.command(name="availTumors")
def availTumors(default_tumors_f:list[str]=default_tumors):

    """
    List of available tumors to simulate
    """
    
    available_cna_tumors:list[str] = ["Bladder-TCC", "Breast-AdenoCa", "Cervix-SCC", "CNS-GBM", "CNS-Oligo", "ColoRect-AdenoCA", "Eso-AdenoCa", "Head-SCC", "Kidney-RCC", "Liver-HCC", "Lung-AdenoCA", "Lung-SCC", "Ovary-AdenoCA", "Panc-AdenoCA", "Prost-AdenoCA", "Skin-Melanoma", "Stomach-AdenoCA", "Uterus-AdenoCA"]
    default_tumors_f_cna:list[str] = [f"{tumor}*" if tumor in available_cna_tumors else tumor for tumor in default_tumors_f]
    
    rows:list[str] = []
    for i in range(0, len(default_tumors_f_cna), 6):
        row:list[str] = default_tumors_f_cna[i:i+6]
        formatted_row:str = "".join(f"{tumor:<{18}}" for tumor in row)
        rows.append(formatted_row)
    formatted_tumors:str = "\n".join(rows)

    click.echo(f"\nThis is the list of available tumor types that can be simulated using oncoGAN - ('*' Available CNA model):\n\n{formatted_tumors}\n")

@click.command(name="vcfGANerator")
@click.option("-@", "--cpus",
              type=click.INT,
              default=1,
              show_default=True,
              help="Number of CPUs to use")
@click.option("--tumor",
              type=click.Choice(default_tumors),
              metavar="TEXT",
              show_choices=False,
              default=None,
              show_default=False,
              help="Tumor type to be simulated. Run 'availTumors' subcommand to check the list of available tumors that can be simulated")
@click.option("-n", "--nCases", "nCases",
              type=click.INT,
              default=1,
              show_default=True,
              help="Number of cases to simulate")
@click.option("--NinT", "nit",
              type=click.FLOAT,
              default=0.0,
              show_default=True,
              help="Normal in Tumor contamination to be taken into account when adjusting VAF for CNA-SV events (e.g. 0.20 = 20%)")
@click.option("--template", "template",
              type=click.Path(exists=True, file_okay=True),
              default=None,
              show_default=False,
              help="File in CSV format with the number of each type of mutation to simulate for each donor (template available on GitHub)")
@click.option("-r", "--refGenome", "refGenome",
              type=click.Path(exists=True, file_okay=True),
              required=True,
              help="hg19 reference genome in fasta format")
@click.option("--prefix",
              type=click.STRING,
              help="Prefix to name the output. If not, '--tumor' option is used as prefix")
@click.option("--outDir", "outDir",
              type=click.Path(exists=False, file_okay=False),
              default=os.getcwd(),
              show_default=False,
              help="Directory where save the simulations. Default is the current directory")
@click.option("--hg19", "hg19",
              is_flag=True,
              required=False,
              help="Transform the mutations to hg19. Default hg38")
@click.option("--mut/--no-mut", "simulateMuts",
              is_flag=True,
              required=False,
              default=True,
              show_default=True,
              help="Simulate mutations")
@click.option("--CNA-SV/--no-CNA-SV", "simulateCNA_SV",
              is_flag=True,
              required=False,
              default=True,
              show_default=True,
              help="Simulate CNA and SV events")
@click.option("--plots/--no-plots", "savePlots",
              is_flag=True,
              required=False,
              default=True,
              show_default=True,
              help="Save plots")
@click.option("--clones", "clones",
              type=click.STRING,
              default=None,
              show_default=False,
              help="Subclones of each donor: comma separated '<parent>><clone>:<fraction>' values (e.g. 'C0>C1:0.4,C1>C2:0.2'), where fraction is the fraction of tumor cells that belong only to that subclone at the end of the simulation. Subclones must be defined in order (C1, C2...), and the parent is optional ('C1:0.4' descends from a random previous clone). The rest of the cells belong to the truncal clone (C0). Use 0 for no subclones. Default is a random tree for each donor. Quote the value, since '>' is a shell redirection. Check the README for more details")
@click.option("--simcha/--no-simcha", "saveSimcha",
              is_flag=True,
              required=False,
              default=False,
              show_default=True,
              help="Save the SimChA inputs (config and clonal tree) and results of each donor in a '_simcha' directory")
@click.option("--AF-noise/--no-AF-noise", "afNoise",
              is_flag=True,
              required=False,
              default=True,
              show_default=True,
              help="Add sequencing noise to the AF (reads sampled with '--depth' coverage) when simulating CNA-SV events. If not, the AF is the expected value from the copy number and clone structure")
@click.option("--depth", "depth",
              type=click.IntRange(min=1),
              default=60,
              show_default=True,
              help="Mean sequencing depth used to add noise to the AF")
@click.version_option(version=VERSION,
                      package_name="OncoGAN",
                      prog_name="OncoGAN")
def oncoGAN(cpus, tumor, nCases, nit, template, refGenome, prefix, outDir, hg19, simulateMuts, simulateCNA_SV, savePlots, clones, saveSimcha, afNoise, depth):

    """
    Command to simulate mutations (VCF), CNAs and SVs for different tumor types using a Flow-Matching Diffusion model
    """
    
    # set_start_method("spawn", force=True) #For debugging in VSCode
    
    # Check that CLI parameters are correct
    if tumor is None and template is None:
        raise click.UsageError("You must provide either a tumor type using the '--tumor' option or a template using the '--template' option. Run 'availTumors' subcommand to check the list of available tumors that can be simulated.")
    if tumor is not None and template is not None:
        raise click.UsageError("You cannot provide both a tumor type using the '--tumor' option and a template using the '--template' option at the same time. Please choose one of the two options. Run 'availTumors' subcommand to check the list of available tumors that can be simulated.")

    # Check the clone structure
    clone_structure:list[tuple[float, str|None]]|None = None
    if clones is not None:
        try:
            clone_structure = parse_clones(clones)
        except ValueError as error:
            raise click.UsageError(f"'--clones': {error}")

    # Create the output directory if it doesn't exist
    if not os.path.exists(outDir):
        os.makedirs(outDir)
    
    # Simulate counts for each type of mutation
    if template is None:
        counts:pd.DataFrame = simulate_counts(tumor, nCases)
        prefix_list:tuple[str, ...] = tuple(f"{(prefix or 'sim')}{idx+1}" for idx in range(nCases))
        nit_list:tuple[float, ...] = tuple(nit for _ in range(nCases))
        clone_list:tuple[list|None, ...] = tuple(clone_structure for _ in range(nCases))
        counts_tumor_tag:tuple[str, ...] = tuple(counts.pop('Tumor').to_list())
        counts_total:pd.Series = counts.sum(axis=1).astype(int)
    else:
        counts:pd.DataFrame = validate_template(template, default_tumors)
        prefix_list:tuple[str, ...] = tuple(counts.pop('ID').to_list())
        nit_list:tuple[float, ...] = tuple(counts.pop('NinT').to_list())
        # Donors without a clone structure in the template use the '--clones' option (or a random tree)
        clone_list:tuple[list|None, ...] = tuple(clone_structure if pd.isna(donor_clones) else parse_clones(donor_clones) for donor_clones in counts.pop('Clones'))
        counts_tumor_tag:tuple[str, ...] = tuple(counts.pop('Tumor').to_list())
        counts_total:pd.Series = counts.sum(axis=1).astype(int)

    # Simulate sex
    sex:list[str] = simulate_sex(counts_tumor_tag)
    
    if simulateMuts:
        # Simulate mutational signatures (SBS and ID)
        signatures:dict = simulate_signatures(counts)
        
        # Simulate genomic pattern profiles
        genomic_patterns:pd.DataFrame = simulate_genomic_profile(counts_tumor_tag, counts_total, sex)

        # Simulate driver profiles
        driver_profiles:pd.DataFrame = simulate_driver_profile(counts_tumor_tag)
        driver_mutations:dict = select_driver_mutations(counts_tumor_tag, driver_profiles, refGenome)
        counts_drivers_total:pd.Series = counts_total + driver_profiles.sum(axis=1)
        
        # Simulate VAFs or leave them empty to be simulated depending on CNA status
        mut_vafs:dict = {}
        if not simulateCNA_SV:
            # Simulate donor and mutations VAFs
            donor_vaf_ranks:tuple[str, ...] = simulate_vaf_rank(counts_tumor_tag)
            mut_vafs = simulate_mut_vafs(counts_tumor_tag, donor_vaf_ranks, counts_drivers_total, nit_list)
        else:
            mut_vafs = {idx: [0.0] * counts_drivers_total[idx] for idx in range(len(counts_tumor_tag))}
            
    if simulateCNA_SV:
        # Simulate CNA and SV profiles
        simcha_dir_list:tuple[str, ...]|None = tuple(f"{outDir}/{tumor if tumor is not None else case_tumor}_{prefix_list[idx]}_simcha" for idx, case_tumor in enumerate(counts_tumor_tag)) if saveSimcha else None
        cna_profile, sv_profile, clone_trees, clone_segments = simulate_cna_sv_profile(counts_tumor_tag, sex, hg19, prefix_list, clone_list, simcha_dir_list)

    # Assemble one donor at a time
    for idx, case_tumor in tqdm(enumerate(counts_tumor_tag), desc = "Donors"):
        output:str = f"{outDir}/{tumor if tumor is not None else case_tumor}_{prefix_list[idx]}"
        
        if simulateMuts:
            case_signatures:pd.DataFrame = signatures[idx].reset_index(drop=True)
            case_genomic_pattern:pd.Series = genomic_patterns.iloc[idx]
            case_driver_mutations:pd.Series = driver_mutations[idx].reset_index(drop=True)
            case_mut_vafs:list[float] = mut_vafs[idx]

            # Generate the chromosome and position of the mutations
            case_genomic_positions:pd.DataFrame = assign_genomic_positions(case_signatures, case_genomic_pattern, refGenome, cpus)
        
            # Create the VCF output 
            case_vcf:pd.DataFrame = pd2vcf(case_genomic_positions, case_driver_mutations, case_mut_vafs, prefix=prefix_list[idx])
            
            # Convert from hg19 to hg38
            if not hg19:
                case_vcf = hg19tohg38(case_vcf)

        if simulateCNA_SV:
            case_cna:pd.DataFrame = cna_profile[idx]
            case_sv:pd.DataFrame = sv_profile[idx]
            case_clones:pd.DataFrame = clone_trees[idx]
            case_segments:pd.DataFrame = clone_segments[idx]

            if simulateMuts:
                case_nit:float = nit_list[idx]
                case_vcf, case_event_history = update_vafs_cna(case_vcf, case_sv, case_clones, case_segments, case_nit, sex[idx], hg19, depth if afNoise else None)
        
        # Write the outputs
        if simulateMuts and simulateCNA_SV:
            with open(f"{output}.vcf", "w+") as out:
                out.write("##fileformat=VCFv4.2\n")
                out.write(f"##fileDate={date.today().strftime('%Y%m%d')}\n")
                out.write(f"##source=OncoGAN-v{VERSION}\n")
                out.write(f"##reference={'hg19' if hg19 else 'hg38'}\n")
                out.write(f"##sex={sex[idx]}\n")
                out.write(f"##purity={1 - nit_list[idx]:.2f}\n")
                out.write('##INFO=<ID=MUTID,Number=A,Type=Integer,Description="Mutation ID">\n')
                if afNoise:
                    out.write('##INFO=<ID=AF,Number=A,Type=Float,Description="Allele frequency sampled from DP reads, given the expected one from the purity, the copy number and the cell fraction of each clone">\n')
                    out.write('##INFO=<ID=DP,Number=A,Type=Integer,Description="Simulated sequencing depth at the mutation position">\n')
                else:
                    out.write('##INFO=<ID=AF,Number=A,Type=Float,Description="Expected allele frequency given the purity, the copy number and the cell fraction of each clone (without sampling noise)">\n')
                out.write('##INFO=<ID=TA,Number=.,Type=String,Description="Total number of alleles at the mutation position in each clone that inherited the mutation (clone:alleles)">\n')
                out.write('##INFO=<ID=AL,Number=.,Type=String,Description="Alleles carrying the mutation in each clone that inherited it (clone:alleles separated by |, or clone:. if the mutation was lost in that clone). H1 and H2 are the parental haplotypes, and each _dup<event_id> suffix is a copy made by that event in the _sv.tsv file">\n')
                out.write('##INFO=<ID=CCF,Number=A,Type=Float,Description="Cancer cell fraction: fraction of tumor cells carrying the mutation (clones that inherited it, excluding those where it was lost)">\n')
                out.write('##INFO=<ID=MS,Number=A,Type=String,Description="Mutation type or mutational signature assigned to each mutation. Available options are: SBS (single base substitution signature), DNP (dinucleotide polymorphism), TNP (trinucleotide polymorphism), ID (indel signature) and driver_* (driver mutation sampled from real donors)">\n')
                out.write('##INFO=<ID=SBSCTX,Number=A,Type=String,Description="SBS96 context">\n')
                out.write('##INFO=<ID=IDCTX,Number=A,Type=String,Description="Indel context">\n')
                out.write('##INFO=<ID=HPR,Number=A,Type=String,Description="Homopolymer reference">\n')
                out.write('##INFO=<ID=MHR,Number=A,Type=String,Description="Microhomology reference">\n')
            case_vcf.to_csv(f"{output}.vcf", sep="\t", index=False, mode = "a")
            case_cna.to_csv(f"{output}_cna.tsv", sep="\t", index=False)
            case_sv.drop(columns=['segment']).to_csv(f"{output}_sv.tsv", sep="\t", index=False)
            case_clones.to_csv(f"{output}_clones.tsv", sep="\t", index=False)
            case_event_history.to_csv(f"{output}_events_order.tsv", sep="\t", index=False)
        elif simulateMuts and not simulateCNA_SV:
            with open(f"{output}.vcf", "w+") as out:
                out.write("##fileformat=VCFv4.2\n")
                out.write(f"##fileDate={date.today().strftime('%Y%m%d')}\n")
                out.write(f"##source=OncoGAN-v{VERSION}\n")
                out.write(f"##reference={'hg19' if hg19 else 'hg38'}\n")
                out.write(f"##sex={sex[idx]}\n")
                out.write(f"##purity={1 - nit_list[idx]:.2f}\n")
                out.write('##INFO=<ID=MUTID,Number=A,Type=Integer,Description="Mutation ID">\n')
                out.write('##INFO=<ID=AF,Number=A,Type=Float,Description="Allele Frequency">\n')
                out.write('##INFO=<ID=MS,Number=A,Type=String,Description="Mutation type or mutational signature assigned to each mutation. Available options are: SBS (single base substitution signature), DNP (dinucleotide polymorphism), TNP (trinucleotide polymorphism), ID (indel signature) and driver_* (driver mutation sampled from real donors)">\n')
                out.write('##INFO=<ID=SBSCTX,Number=A,Type=String,Description="SBS96 context">\n')
                out.write('##INFO=<ID=IDCTX,Number=A,Type=String,Description="Indel context">\n')
                out.write('##INFO=<ID=HPR,Number=A,Type=String,Description="Homopolymer reference">\n')
                out.write('##INFO=<ID=MHR,Number=A,Type=String,Description="Microhomology reference">\n')
            case_vcf.to_csv(f"{output}.vcf", sep="\t", index=False, mode = "a")
        elif not simulateMuts and simulateCNA_SV:
            case_cna.to_csv(f"{output}_cna.tsv", sep="\t", index=False)
            case_sv.drop(columns=['segment']).to_csv(f"{output}_sv.tsv", sep="\t", index=False)
            case_clones.to_csv(f"{output}_clones.tsv", sep="\t", index=False)
        
        # Plot CNA profile
        if simulateCNA_SV and savePlots:
            plot_cna(f"{output}_cna.tsv", f"{output}_cna_profile.png")
