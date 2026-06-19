# Geometric Pharmacophore Alignment
Dock small molecules onto a pharmacophore model by aligning RDKit chemical features (donors, acceptors, aromatic rings, hydrophobes) to weighted interaction sites, while respecting excluded volumes.
## Requirements
- **Python 3.10.11**
- Dependencies listed in `requirements.txt`
## Setup
1. Clone or download this repository and go to the project folder:
   ```bash
   cd andela

2. Create and activate a virtual environment (recommended):

```
python3.10 -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows
```

3. Install dependencies:
```
pip install -r requirements.txt
```

Run the main script from the project root:

```
python geometric-pharmacophore-alignment.py
```

Progress and scores are printed to the terminal. When finished, you should see:

