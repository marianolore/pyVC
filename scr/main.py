import argparse
import os
import concurrent.futures
import traceback
import time
from utils import *
#from spainn.model import CombinedEnergyForcesSocsModel
from compute_gradients import compute_equilibrium
from compute_gradients import compute_dof
from compute_gradients import H_grad
from compute_gradients import database_single_point
from compute_gradients import root_tracking_db


def run_compute_dof(disp, dof, eig_val_a, eig_vec_a, eig_vec_a_CAS, input_dict, base_folder, path_eq):
    path = os.path.join(base_folder, disp, dof)
    compute_dof(eig_val_a, eig_vec_a, eig_vec_a_CAS, input_dict, path, path_eq)


def main(input_file,overrides):
    start_time = time.time()
    #input file must be in the folder where the calculation is run
    input_dict = read_input(os.getcwd(), input_file, overrides)
    base_folder = input_dict['base_folder']
    if base_folder == 'current_folder':
        base_folder = os.getcwd()

    path_eq=os.path.join(base_folder,input_dict['eq_dir'])


    #Set type of calculation

    if input_dict['calculation'] == 'overlap':

       #H_soc at equilibrium
       eig_val_a, eig_vec_a , eig_vec_a_CAS, H_soc_dim=  compute_equilibrium(input_dict, path_eq)

       #Read dof_dir and disp_dir:
       with open(os.path.join(base_folder,input_dict['dof_dir']), 'r') as file:
           dof_dir = [line.strip() for line in file]
       disp_dir = input_dict['disp_dir'].split()   

       nproc =  int(input_dict['nproc'])

       with concurrent.futures.ProcessPoolExecutor(max_workers=nproc) as executor:
           futures = [executor.submit(run_compute_dof, disp, dof, eig_val_a, eig_vec_a, eig_vec_a_CAS, input_dict, base_folder, path_eq) for disp in disp_dir for dof in dof_dir]

           for future in concurrent.futures.as_completed(futures):
               try:
                   future.result()
               except Exception as e:
                   print(f"Task raised an exception: {e}")
                   traceback.print_exc()
    

    elif input_dict['calculation'] == 'H_grad':          

       #H_soc at equilibrium
       eig_val_a, eig_vec_a , _ , H_soc_dim=  compute_equilibrium(input_dict, path_eq)

       #Read dof_dir and disp_dir:
       with open(os.path.join(base_folder,input_dict['dof_dir']), 'r') as file:
           dof_dir = [line.strip() for line in file]
       disp_dir = input_dict['disp_dir'].split()    


       H_grad(eig_val_a, 
              eig_vec_a, 
              input_dict,
              H_soc_dim,
              path_eq,
              disp_dir, 
              dof_dir, 
              base_folder)

    elif input_dict['calculation'] == 'single_point':

        _ , _ , _ , _ =  compute_equilibrium(input_dict, path_eq)

        database_single_point(input_dict , path_eq)

    elif input_dict['calculation'] == 'root_tracking':

        root_tracking_db(input_dict , path_eq)

    elif input_dict['calculation'] == 'train_nn':   

        from train_nn import train_nn

        train_nn(input_dict)

    elif input_dict['calculation'] == 'sharc_nn':

        from sharc_nn import run_sharc_nn

        run_sharc_nn(input_dict)
    
    elif input_dict['calculation'] == 'HT_analysis':

        from ASE_database import database_HT

        database_HT(input_dict)
    
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"Execution time: {execution_time:.2f} seconds")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vibronic couplings")

    # Argument for input file
    parser.add_argument(
        "-i", "--input",
        help="The path to the input configuration file",
        required=True
    )
    parser.add_argument(
            "-key", 
            "--key_override", 
            help="Comma-separated key-value pairs to override in the format 'key1=value1, key2=value2'.")
    
    args = parser.parse_args()

    # Extract key-value overrides
    overrides = {}
    if args.key_override:
        try:
            pairs = args.key_override.split(',')
            for pair in pairs:
                key, value = pair.split('=')
                overrides[key.strip()] = value.strip()
        except ValueError:
            raise ValueError("Invalid format for key override. Use 'key1=value1, key2=value2'.")
    

    # Pass the input file argument to main
    main(args.input, overrides)    
