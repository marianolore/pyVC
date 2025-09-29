# src/sharc_nn.py

#from utils import *
import numpy as np
import spainn
from spainn.interface.sharcinterface import SHARC_NN
from spainn.model import CombinedEnergyForcesSocsModel

def run_sharc_nn(input_dict):
    
    #atoms
    symbols = extract_symbols(input_dict['eq_geo'])


    #energy threshold
    th = {'energy': float(input_dict['en_th'])}

    #setup nacs
    if input_dict['smooth_nacs'] == 'yes':
        nac_key = None

    #setup properties
    properties_nn = input_dict['properties_nn'].split()

    #setup cutoff
    cutoff = float(input_dict['cutoff'])

    
    #input sharc
    input_sharc = input_dict['input_sharc'] 


    #setup models
    models = input_dict['models_al'].split()


    #setup states
    states = {'n_singlets': int(input_dict['nn_states'].split()[0]),
              'n_doublets': int(input_dict['nn_states'].split()[1]),
              'n_triplets': int(input_dict['nn_states'].split()[2]),
              'n_quartets': int(input_dict['nn_states'].split()[3]),
              'n_quintets': int(input_dict['nn_states'].split()[4])
              }


    #setup potential
    nn = SHARC_NN(modelpath = models,
                  atoms = symbols,
                  n_states = states,
                  thresholds = th,
                  cutoff = cutoff,
                  nac_key = nac_key,
                  properties = properties_nn
                  )

    #run sharc
    nn.run_sharc(input_sharc,0)



    return None


def extract_symbols(eq_geo):

    geo_file = open(eq_geo).readlines()
    symbols = []
 
    for num, line in enumerate(geo_file):
        if num > 1:
            symbols.append(line.split()[0])

    return symbols
