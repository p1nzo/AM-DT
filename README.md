## Reduced Order Model (ROM) builder for Direct Firing Furnace (DFF) configuration: Reduced order model for digital twin with application for off-line control of large-scale industrial furnace
### (Detailed information on how to use and what the code does is in ```DT.ipynb```)
***ROM builder for ArcelorMittal***, with code implemented in a *jupyter notebook* for easy use and reproducibility of the training. \
Hierarchical order of folders must be respected, otherwise the folder paths in the code must change accordingly.
```
main
 |
 ├── DATA ──── plane-xz-strip-middle_outlet/      # Simulation data
 |         |               └── burners_bot_species/     # Simulation data relative to species and temperature at the flame section
 |         |               └── chimney_species/     # Simulation data relative to species and temperature at the chimney outlet
 |         └── cases_parameters.csv      # .csv containing the operating conditions
 |         └── avg_temp.csv      # .csv containing strip outlet temperature for reference
 |
 └── SRC/       # Auxiliary codes (libraries for ROM construction and GPR training)
 └── DT.ipynb
 └── config.json       # File to set the training parameters
 └── train.py       # File to train the GPR (alternative to jupyter notebook in .ipynb)
```

*NB*: The data that support the findings of this study are not completely publicly available due to restrictions related to the proprietary nature of the industrial data provided by ArcelorMittal. The data may be available from the authors upon reasonable request, subject to permission from ArcelorMittal. The ones here reported are examples to let the user run the code (the data are normalized).


