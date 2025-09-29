# src/ASE_database.py

from utils import *
from calculations import reorder_RMES 
import os
import numpy as np
import json
from schnetpack.data import ASEAtomsData
from schnetpack.data import BaseAtomsData
from ase.io import read
from ase.io import write
from ase.db import connect
from ase.units import Bohr

au2cm = 2.1947463136314e+5
cm2au = 1/au2cm

def read_geom(name,path):
    geo=read(os.path.join(path,name))
    #convert coordinates in bohr
    geo.positions = geo.get_positions() * (1/Bohr)
    return geo

def read_energies(name,path):
    energies = read_array(name,path)
    #convert back to Hartree
    energies *= cm2au
    energies = np.array([energies])
    #convert to float64, needed for pytorch
    energies = energies.astype(np.float64)
    return energies

def read_forces(multiplicities, roots, name, path):

    n_states = 0
    for i in roots:
        n_states += i   

    forces = read_array(name,path)

    n_atoms = int(len(forces)/n_states)

    #reshape in spainn format
    forces = forces.reshape(n_atoms,n_states,3)

    #convert to float64, needed for pytorch
    forces = forces.astype(np.float64)

    return forces


def read_nacs(nacs_spainn, n_nacs_couplings):

    n_atoms = int(len(nacs_spainn)/n_nacs_couplings)

    #reshape in spainn format
    nacs_real = (nacs_spainn.reshape(n_atoms,n_nacs_couplings,3)).real
    
  
  

    nacs_imag = (nacs_spainn.reshape(n_atoms,n_nacs_couplings,3)).imag



    return nacs_real, nacs_imag


def read_socs(name,path):

    socs = np.array([read_array(name,path)])
    #convert to float64, needed for pytorch. 
    socs = socs.astype(np.float64)#*cm2au
    return socs

def read_rmes(val, val_idx , path):

    rmes = np.array([read_array(val,path)])
    rmes_idx = np.array([read_array(val_idx, path)])
    
    #convert to float64, needed for pytorch. 
    rmes = rmes.astype(np.float64)#*cm2au

    return rmes, rmes_idx


def check_ase_database(database):
    #Check if a file is a valid ASE database.
    if not os.path.isfile(database):
        return False

    try:
        with connect(database) as db:  # Try opening the file as an ASE database
            # Test a simple query to ensure the file is a valid database
            db.count()
        return True
    except Exception as e:
        print(f"{filename} is not a valid ASE database. Error: {e}")
        return False

def create_database(db_metadata_units, database):
    ASEAtomsData.create(
            f'{database}',
            distance_unit='Bohr', #coordinates in Bohr!
            property_unit_dict = json.loads(db_metadata_units),
            atomrefs = {})
    return None

def update_database_metadata(meta,database):
    db = connect(f'{database}')
    metadata_ori = db.metadata
    db.metadata={**metadata_ori,**json.loads(meta)}
    return None

def update_database_properties(geo, energy, forces, nacs, socs, rmes, rmes_idx, ci_vec, soc_energy, root_tracking, database):
    properties = {'energy': energy, 
                  'forces': forces, 
                  'nacs': nacs,
                  'smooth_nacs': nacs,
                  'socs': socs,
                  'rmes': rmes,
                  'rmes_idx': rmes_idx,
                  'ci_vec': ci_vec,
                  'soc_energy': soc_energy,
                  'root_tracking': root_tracking}
    db = connect(f'{database}')
    db.write(geo, data = properties)
    return None

def db2array(key, input_dict):

    #connect to database
    db = connect(input_dict['database'])

    #extract quantity
    key_array = np.array([db[i].data[f'{key}'] for i in range(1,len(db)+1)])


    return key_array


def atom2array(input_dict):

    #connect to database
    db = connect(input_dict['database'])

    #extract quantity
    key_array = np.array([db.get(id=(i)) for i in range(1,len(db)+1)])


    return key_array


def database_HT(input_dict):

    # Loop over all files in the folder
    for filename in os.listdir(input_dict['HT_folder']):
        
        if filename.endswith(".out"):

            filepath = os.path.join(folder, filename)
            
          



