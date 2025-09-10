# Atomic Miscibility and Phase Separation Analysis from LAMMPS .dump Files
Author: Varun Gabbita

## Overview
This script analyzes atomic configurations from LAMMPS .dump files to: 
- Detect Fe clustering behavior in an Mg-Si-O-Fe system
- Classify atoms into Fe-rich and non-Fe-rich regions based on local neighborhood
- Compute the conditional probabilities for each atom
- Plot the conditional probabilities and measure the immiscibility of the system
- Classify metal region and silicate region
- Output the composition summary of the system
- Output a new .dump file that visualizes the different phases

## File Structure
```
miscib_analysis_final/
│
├── Miscibility_Analysis.py
├── /250GPa - 7000K/
│   ├── npt.dump        # Input file
│   ├── Graphs/
|       ├── histogram.png
|       └── TotalDistribution.png
│   └── Output_Files/
│       ├── Pcond_Values/
│           ├── pFe.csv
│           └── 1 - pNonFe_7000K.csv
|       ├── immisc_region_viz.dump
|       ├── npt_lastframe.dump
└── /MolecularModTools/OutputInfo/ReadBox.py
```
## Configuration
Modify the following sections at the top of the script as needed
```
base_dir = os.path.join(PROJECT_ROOT, "250GPa - 7000K")
```

## How to Run
Run the script from terminal
```
python Miscibility_Analysis.py
```

`process_dump_file()` will:
- Load .dump file
- Classify atoms into Fe-rich and non-Fe-rich regions
- Save per-frame conditional probabilities

`analyze_region_miscibility()` will: 
- Plot the conditional probability values as a histogram
- Fit a distribution curve to the silicate region and metal region to locate the peaks
- Estimate system miscibility by taking the difference of the two peaks
- Use thresholds to count element composition and calculate atomic fractions
- Output a new dump file that allows for visualization of each phase

Once `process_dump_file()` has been run once, its execution can be commented out to save time when analyzing

If you want to analyze a different element other than Fe, change `4` in the line `desired_atom_type = 4`
to be your desired atom type 


## Outputs
### Immiscibility Measure
Printed in terminal as a number between 0 (fully miscible) and 1 (fully immiscible)
Calculated based on the distance between the silicate peak and the metal peak

### CSVs
`composition_summary.csv` - contains the count of each element at the central part of the metal and silicate region
`element_fraction_summary.csv` - contains the atomic fractions for each element based on the counts in `composition_summary.csv`

### Cluster Visualization
To view the clustering of atoms in OVITO, use the `immisc_region_viz.dump` files located
in `../250GPa - 7000K/OutputFiles/`