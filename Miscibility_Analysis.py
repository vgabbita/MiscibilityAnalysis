import os
default_n_threads = 8
os.environ['OPENBLAS_NUM_THREADS'] = f"{default_n_threads}"
os.environ['MKL_NUM_THREADS'] = f"{default_n_threads}"
os.environ['OMP_NUM_THREADS'] = f"{default_n_threads}"
import sys
import pandas as pd
import numpy as np
from scipy.spatial import KDTree
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from scipy.stats import skewnorm
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(BASE_DIR)
outputinfo_path = os.path.join(PROJECT_ROOT, "MolecularModTools", "OutputInfo")
sys.path.append(outputinfo_path)
from ReadBox import read_lammpstrj_dump  # Use .dump reader from MolecularModTools

# === CONFIGURATION ===
base_dir = os.path.join(PROJECT_ROOT, "250GPa - 7000K")

output_path = os.path.join(base_dir, "OutputFiles")
os.makedirs(output_path, exist_ok=True)

pcond_path = os.path.join(output_path, "Pcond_Values")
os.makedirs(pcond_path, exist_ok=True)

graphs_dir = os.path.join(base_dir, "Graphs")
os.makedirs(graphs_dir, exist_ok=True)

desired_atom_type = 4  # Fe
# ======================

def process_dump_file():
    '''
    Process LAMMPS .dump file to calculate conditional probabilities for each atom.
    '''
    dump_file = os.path.join(base_dir, "npt.dump")
    dump_interval = 100        # Read every 100th frame
    nNB = 100                  # Track 100 nearest neighbors per atom
    print(f"\n=== Processing ===")
    frames, atom_type_global = read_lammpstrj_dump(dump_file, interval=dump_interval)

    time_list = []
    all_Pcond_A, all_Pcond_B = [], []

    for index, (step, coordinates, box_vectors) in enumerate(frames):
        print(f'Processing frame {index} (timestep {step})')
        xyz = np.array(coordinates)
        kdtree = KDTree(xyz)
        dist, points = kdtree.query(xyz, nNB)
        Type = np.array(atom_type_global)       
        Type_label = np.where(Type == desired_atom_type, 1, 2)        # Fe = 1 (A), non-Fe = 2 (B)
        Natoms = len(coordinates)

        # Neighborhood typing
        df_type = pd.DataFrame(np.reshape(Type_label[points], (Natoms, nNB))).astype(int)
        xi = pd.DataFrame(df_type[0])  # Central atom type
        df_nb = df_type.drop(columns=[0], axis=1)  # Neighbors

        xi['nbA'] = (df_nb == 1).sum(axis=1)
        xi['nbB'] = (df_nb == 2).sum(axis=1)

        xi_A = list(xi.groupby(0))[0][1].groupby(['nbA', 'nbB']).size()
        xi_B = list(xi.groupby(0))[1][1].groupby(['nbA', 'nbB']).size()
        total_group = xi.groupby(['nbA', 'nbB']).size()


        # Calculate conditional probabilities
        group_A_frac = (xi_A / total_group).to_dict()  # {(nbA, nbB): probability}
        group_B_frac = (xi_B / total_group).to_dict()  # {(nbA, nbB): probability}

        # Initialize per-atom arrays in dump order
        cond_probs_A_ordered = np.zeros(Natoms)
        cond_probs_B_ordered = np.zeros(Natoms)

        for i, row in xi.iterrows():
            nbA, nbB, atom_type = row['nbA'], row['nbB'], row[0]
            if atom_type == 1:  # Fe
                cond_probs_A_ordered[i] = group_A_frac.get((nbA, nbB), np.nan)
                cond_probs_B_ordered[i] = np.nan
            else:  # Non-Fe
                cond_probs_B_ordered[i] = group_B_frac.get((nbA, nbB), np.nan)
                cond_probs_A_ordered[i] = np.nan

        cond_probs_A_ordered = cond_probs_A_ordered[~np.isnan(cond_probs_A_ordered)]
        cond_probs_B_ordered = cond_probs_B_ordered[~np.isnan(cond_probs_B_ordered)]

        # Append to master lists (preserving atom order, same length as Natoms)
        all_Pcond_A.append(cond_probs_A_ordered) # Fe atoms
        all_Pcond_B.append(1 - cond_probs_B_ordered) # Non-Fe atoms in terms of Fe probability
        time_list.append(index * 1)


        #Save last frame for k-labeling later
        if index == len(frames) - 1:
            out_path = os.path.join(output_path, f"npt_lastframe.dump")
            with open(dump_file, 'r') as f:
                lines = f.readlines()
            frame_indices = [i for i, line in enumerate(lines) if "ITEM: TIMESTEP" in line]
            last_frame_start = frame_indices[-1]
            with open(out_path, 'w') as out:
                out.writelines(lines[last_frame_start:])

    # Save output
    Pcond_A = pd.DataFrame(all_Pcond_A).T
    Pcond_A.columns = time_list
    Pcond_B = pd.DataFrame(all_Pcond_B).T
    Pcond_B.columns = time_list

    Pcond_A.to_csv(os.path.join(pcond_path, f'pFe.csv'), index=False)
    Pcond_B.to_csv(os.path.join(pcond_path, f'1 - pNonFe.csv'), index=False)
    print(f"Saved pFe.csv and 1 - pNonFe.csv to {output_path}")


def analyze_region_and_miscibility():
    '''
    Analyze conditional probabilities to determine miscibility and generate visualizations.
    '''
    ratio = 0.6  # Use last 40% of frames
    file_A = os.path.join(pcond_path, f'pFe.csv')  # Fe-atoms
    file_B = os.path.join(pcond_path, f'1 - pNonFe.csv') # Non-Fe atoms
    print(f"\n=== Processing ===")

    miscible = False 
    # Load and process Fe atoms (Type A)
    df_A = pd.read_csv(file_A)
    calc_A = df_A.T.tail(int(df_A.shape[1] * ratio))
    a = pd.concat([calc_A.iloc[x, :] for x in np.arange(0,calc_A.shape[0],1)],axis=0).dropna()
    a = pd.DataFrame(a, columns=['p'])

    # Only the last frame for composition summary
    a_last_frame = pd.DataFrame(calc_A.iloc[-1, :])
    a_last_frame.columns = ['p']

    # Flatten Pcond values into a single series for A atoms
    rounded_pcond_A = a['p'].round(6)

    # Count frequency of each rounded value
    pcond_counts_A = rounded_pcond_A.value_counts().sort_index()


    # Load and process Non-Fe atoms (Type B)
    df_B = pd.read_csv(file_B)
    calc_B = df_B.T.tail(int(df_B.shape[1] * ratio))
    b = pd.concat([calc_B.iloc[x, :] for x in np.arange(0,calc_B.shape[0],1)],axis=0).dropna()
    b = pd.DataFrame(b, columns=['p'])

    # Only last frame for composition counting
    b_last_frame = pd.DataFrame(calc_B.iloc[-1, :])
    b_last_frame.columns = ['p']

    rounded_pcond_B = b['p'].round(6)

    pcond_counts_B = rounded_pcond_B.value_counts().sort_index()

    # Combine all rounded Pcond values to ensure common x-axis
    all_pconds = sorted(set(rounded_pcond_A) | set(rounded_pcond_B))

    # Create aligned counts (fill missing with 0)
    counts_A = [pcond_counts_A.get(val, 0) for val in all_pconds]
    counts_B = [pcond_counts_B.get(val, 0) for val in all_pconds]
    counts_total = np.array(counts_A) + np.array(counts_B)

    #------- Fitting a curve to the data --------   
    x = np.array(all_pconds, dtype=float) 
    x_vals = np.linspace(x.min(), x.max(), 1000)
    x_fit = x_vals.reshape(-1, 1)

    #Skew Normal
    data_skew_total = []
    for val, count in zip(x, counts_total):
        data_skew_total.extend([val] * count)
    data_skew_total = np.array(data_skew_total)
    shape_total, loc_total, scale_total = skewnorm.fit(data_skew_total) 
    pdf_skew_total = skewnorm.pdf(x_fit, shape_total, loc_total, scale_total)  
    peak_skew_total = x_fit[np.argmax(pdf_skew_total)]

    # Kmeans clustering
    data_for_kmeans_total = np.array(data_skew_total).reshape(-1, 1)
    #data_for_kmeans_total = data_for_kmeans_total[~np.isnan(data_for_kmeans_total)]
    kmeans_total = KMeans(n_clusters=2, random_state=0).fit(data_for_kmeans_total)
    labels_total = kmeans_total.labels_

    cluster_1_total = data_for_kmeans_total[labels_total == 0]
    cluster_2_total = data_for_kmeans_total[labels_total == 1]

    shape1_total, loc1_total, scale1_total = skewnorm.fit(cluster_1_total)
    shape2_total, loc2_total, scale2_total = skewnorm.fit(cluster_2_total)

    pdf1_total = skewnorm.pdf(x_vals, shape1_total, loc1_total, scale1_total)
    peak_x1_total = x_vals[np.argmax(pdf1_total)]
    pdf2_total = skewnorm.pdf(x_vals, shape2_total, loc2_total, scale2_total)
    peak_x2_total = x_vals[np.argmax(pdf2_total)]


    # Plot the two skew normal fits to visualize the peaks
    plt.figure(figsize=(10, 6))
    plt.plot(x_vals, pdf1_total, label='Cluster 1', color='blue')
    plt.axvline(peak_x1_total, color='blue', linestyle='--', label=f'Peak of Cluster 1: {peak_x1_total:.4f}')
    plt.plot(x_vals, pdf2_total, label='Cluster 2', color='blue')
    plt.axvline(peak_x2_total, color='blue', linestyle='--', label=f'Peak of Cluster 2: {peak_x2_total:.4f}')

    plt.legend()
    plt.xlabel('Pcond')
    plt.ylabel('Density')
    plt.title('Skew Normal Fits to Clusters')
    plt.savefig(os.path.join(graphs_dir, 'TotalDistribution.png'), dpi=300)
    plt.close()

    silicate_peak = min(peak_x1_total, peak_x2_total)
    metal_peak = max(peak_x1_total, peak_x2_total)
    immiscibility = metal_peak - silicate_peak
    #--------------------------------------------

    # Use 0.005 for less miscible systems (immiscibilty > ~0.5) and 0.01 for more miscible systems (immiscibility < ~0.5)
    thresh = 0.01 * immiscibility # Takes central part of each region only

    #print(f"Threshold: peak ± {thresh}")

    visualization_thresh = 10 * thresh # Threshold that allows for clear visualization of regions in Ovito (5% of immiscibility value)


    # Used for atomic fraction calculation
    silicate_lower_bound = silicate_peak - thresh  
    silicate_upper_bound = silicate_peak + thresh 
    metal_lower_bound = metal_peak - thresh   
    metal_upper_bound = metal_peak + thresh    

    # Used for visualization in Ovito
    silicate_upper_bound_viz = silicate_peak + visualization_thresh 
    metal_lower_bound_viz = metal_peak - visualization_thresh   

    # Plot of conditional probabilties histogram
    plt.figure(figsize=(12, 6))
    if immiscibility < 0.10: # Can be changed based on system
        miscible = True
    else:
        miscible = False
        plt.axvspan(0, silicate_upper_bound_viz, color='purple', alpha=0.3, label='Silicate Region')
        plt.axvline(silicate_peak, color='blue', alpha=0.3, linestyle='--', label=f'Peak of Silicate Region: {silicate_peak:.4f}')
        plt.axvline(silicate_lower_bound, color='yellow', linestyle='--', label=f'Silicate Atomic Fraction Bounds')
        plt.axvline(silicate_upper_bound, color = 'yellow', linestyle='--')
        plt.axvline(silicate_upper_bound_viz, color = 'purple', linestyle='--', label=f'Silicate Upper Bound for Visualization')

        plt.axvspan(metal_lower_bound_viz, 1, color='green', alpha=0.3, label='Metal Region')
        plt.axvline(metal_peak, color='blue', alpha=0.3, linestyle='--', label=f'Peak of Metal Region: {metal_peak:.4f}')
        plt.axvline(metal_lower_bound, color='yellow', linestyle='--', label=f'Metal Atomic Fraction Bounds')
        plt.axvline(metal_upper_bound, color = 'yellow', linestyle='--')
        plt.axvline(metal_lower_bound_viz, color='green', linestyle='--', label=f'Metal Lower Bound for Visualization')

    bar_width = 0.000005
    plt.bar(x, counts_A, width=bar_width, label='Fe Portion', color='steelblue', edgecolor='blue')
    plt.bar(x, counts_B, width=bar_width, bottom=counts_A, alpha=0.5, color='lightcoral', edgecolor='red', label='Non-Fe Portion')


    plt.xlabel('Conditional Probability Value (Pcond)', fontsize=14)
    plt.ylabel('Frequency', fontsize=14)
    plt.title(f'Histogram of Pcond for All Atoms (Fe + nonFe)', fontsize=16)
    plt.xticks(rotation=90)
    plt.legend()
    plt.tight_layout()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(os.path.join(graphs_dir, 'histogram.png'), dpi=300)
    plt.close()

    if miscible:
        print(f"The system is miscible  -  Immiscibility measure: {immiscibility}")
        # Plot Skew Normal Fit
        plt.figure(figsize=(12, 4))
        plt.plot(x_fit, pdf_skew_total, 'b-', label='Skew Normal Fit (Fe)')
        plt.axvline(peak_skew_total, color='blue', linestyle='--', label=f'Overall Peak (Fe): {peak_skew_total[0]:.4f}')

        plt.xlabel('Pcond', fontsize=14)
        plt.ylabel('Probability Density', fontsize=14)
        plt.title(f'Fe-rich Region Distribution', fontsize=16)
        plt.legend(loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(graphs_dir, 'miscible_distribution.png'), dpi=300)
        plt.close()

    else:
        print(f"The system is immiscible  -  Immiscibility measure: {immiscibility}")
        atom_map = {
            1: 'Mg',
            2: 'Si',
            3: 'O',
            4: 'Fe'
        }

        metal_composition = {
            'O': 0,
            'Mg': 0,
            'Si': 0,
            'Fe': 0,
        }
        silicate_composition = {
            'O': 0,
            'Mg': 0,
            'Si': 0,
            'Fe': 0,
        }
        interface_composition = {
            'O': 0,
            'Mg': 0,
            'Si': 0,
            'Fe': 0,
        }


        # Append k column to lastframe dump
        last_frame_path = os.path.join(output_path, f"npt_lastframe.dump")
        k_dump_out = os.path.join(output_path, f"immisc_region_viz.dump")

        with open(last_frame_path, 'r') as f, open(k_dump_out, 'w') as f_out:
            in_atoms = False
            for line in f:
                if line.startswith("ITEM: ATOMS"):
                    f_out.write(line.strip() + " k\n")
                    in_atoms = True
                    continue
                elif in_atoms:
                    parts = line.strip().split()
                    atom_id = int(parts[0])
                    atom_type = int(parts[1])
                    species = atom_map[atom_type]  
                    k_val = 0 # Default for miscible systems
                    pcond_value = b_last_frame['p'][atom_id - 1] if atom_type != desired_atom_type else a_last_frame['p'][atom_id - len(b_last_frame) - 1]

                    # Calculating composition and atomic fraction using central regions of each phase
                    if pcond_value <= silicate_upper_bound and pcond_value >= silicate_lower_bound: # Delete the condition after "and" for one-sided threshold
                        silicate_composition[species] += 1
                    elif pcond_value > silicate_upper_bound and pcond_value < metal_lower_bound:
                        interface_composition[species] += 1
                    elif pcond_value >= metal_lower_bound and pcond_value <= metal_upper_bound: # Delete the condition after "and" for one-sided threshold
                        metal_composition[species] += 1

                    # Assigning k values for visualization using extended regions of each phase
                    if pcond_value <= silicate_upper_bound_viz:
                        k_val = 0 # Silicate atoms
                    elif pcond_value > silicate_upper_bound_viz and pcond_value < metal_lower_bound_viz:
                        k_val = 2 # Interface atoms
                    elif pcond_value >= metal_lower_bound_viz:
                        k_val = 1 # Metal atoms
                    f_out.write(f"{line.strip()} {k_val}\n")
                else: 
                    f_out.write(line)
                
        # Compute atomic fractions for each element
        total_metal_atoms = sum(metal_composition.values())
        total_silicate_atoms = sum(silicate_composition.values())

        fractions_metal = {
            elem: metal_composition[elem] / total_metal_atoms if total_metal_atoms > 0 else 0
            for elem in metal_composition
        }
        fractions_silicate = {
            elem: silicate_composition[elem] / total_silicate_atoms if total_silicate_atoms > 0 else 0
            for elem in silicate_composition
        }

        # Build dataframe
        fraction_summary = pd.DataFrame({
            "Metal": fractions_metal,
            "Silicate": fractions_silicate
        })

        fraction_summary.index.name = "Element"
        fraction_summary.to_csv(os.path.join(output_path, "element_fraction_summary.csv"))
            
        # Save composition summary
        composition_summary = pd.DataFrame.from_dict({
            'Metal': metal_composition,
            'Silicate': silicate_composition,
            'Interface': interface_composition
        }, orient='index')
        composition_summary.index.name = "Phase"
        composition_summary.to_csv(os.path.join(output_path, 'composition_summary.csv'))
        print(f"Saved composition/atomic fraction summary and immisc_region_viz.dump to {output_path}")
        print("To visualize regions, load immisc_region_viz.dump in Ovito and color code by 'k' property.")

    print(f"Saved all graphs to {graphs_dir}")


if __name__ == "__main__":
    process_dump_file() # This line can be commented out after first run
    analyze_region_and_miscibility()