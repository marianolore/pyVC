# src/utils.py

import os
import sys
import configparser
from io import StringIO 
import numpy as np

def writefile(filename: str, content: str) -> None:
    """
    Write content to a file.

    Args:
        filename (str): The name of the file to write to.
        content (str): The content to write; must be a string.

    Raises:
        TypeError: If the content is not a string.
        IOError: If the file cannot be written to.
    """
    if not isinstance(content, str):
        raise TypeError(f"Content of type {type(content)} cannot be written to file!")

    try:
        with open(filename, 'w') as f:
            f.write(content)
    except IOError:
        print(f"Could not write to file {filename}!")
        sys.exit(14)


def init(A):
    mat=[]
    for i in range(A):
          mat.append([])
    return mat

def zero_diag_of_array(array_input):
    array_output = array_input
    dim = (array_output.shape)[0]
    if isinstance(array_output[0,0,0],np.float128):
     for i in range(dim):
        np.fill_diagonal(array_output[i], 0)
    elif isinstance(array_output[0,0,0],np.complex128):
     for i in range(dim):
        np.fill_diagonal(array_output[i], 0 + 1j*0)
        
    return array_output 


def reorder_dof(dof_dir):
    ordered_dof_dir = sorted(dof_dir, key=lambda x: (int(x.split('_')[0]), int(x.split('_')[1])))
    return ordered_dof_dir


def collect_energies_array(dim, disp_dir, dof_dir, name, base_folder, eq_calc):

    en_array = np.zeros((len(dof_dir),dim,dim), dtype = np.complex128)

    for dof_number, dof in enumerate(reorder_dof(dof_dir)):
        if eq_calc == 'yes':
            path = os.path.join(base_folder, disp_dir, '.', name)
        elif eq_calc == 'no':    
            path = os.path.join(base_folder, disp_dir, dof, name)
        values = np.loadtxt(path, dtype=np.complex128)
        np.fill_diagonal(en_array[dof_number], values)

    return en_array

def collect_ovspinfree(H_soc_dim, nacs_type, method, disp_dir, dof_dir, base_folder):

    ov_spinfree = np.zeros((len(dof_dir),H_soc_dim,H_soc_dim), dtype = np.complex128)
    for dof_number, dof in enumerate(reorder_dof(dof_dir)):
        if ( method == 'CASSCF' or method == 'QD-NEVPT2-diag') and nacs_type == 'full_ov':

            path = os.path.join(base_folder,disp_dir,dof,'ovl_matrix_large.txt')

        if ( method == 'CASSCF' or method == 'QD-NEVPT2-diag') and nacs_type == 'det_ov': 

            path = os.path.join(base_folder,disp_dir,dof,'ovl_matrix_large_det_CAS.txt')

        if method == 'QD-NEVPT2' and nacs_type == 'det_ov':

            path = os.path.join(base_folder,disp_dir,dof,'ovl_matrix_large_det_NEV.txt')
            
        ov_spinfree[dof_number] = np.loadtxt(path, dtype=np.complex128)

    return ov_spinfree

def collect_ov_rot_soc(H_soc_dim, disp_dir, dof_dir, base_folder):

    ov_rot_soc = np.zeros((len(dof_dir),H_soc_dim,H_soc_dim), dtype = np.complex128)
    for dof_number, dof in enumerate(reorder_dof(dof_dir)):
        path_real = os.path.join(base_folder,disp_dir,dof,'ov_matrix_SOCR.txt')
        path_imag = os.path.join(base_folder,disp_dir,dof,'ov_matrix_SOCI.txt')
        real_part = np.loadtxt(path_real, dtype=np.complex128)
        imag_part = np.loadtxt(path_imag, dtype=np.complex128)
        ov_rot_soc[dof_number] = real_part + 1j*imag_part
    
    return ov_rot_soc

def get_info_det_from_orca_output(basenameA,basenameB,method,path_calc,path_eq):

    #Extract information from ORCA output. All info in file A are the same
    #as in file B except for det_block    

    #N_roots and multiplicities taken from CASSCF also when method=QD-NEVPT2

    outA=open(os.path.join(path_eq,f'{basenameA}.out')).readlines()

    if basenameB is not None:
      outB=open(os.path.join(path_calc,f'{basenameB}.out')).readlines()
    
    
    for line_number,line in enumerate(outA):
        if 'Determined orbital ranges:' in line:
            Aline=line_number
            break
        
    N_blocks=int(outA[Aline+8].split()[5]) # number of blocks (different multiplicities)    

    
    counter=0
    N_roots=[]
    multiplicities=[]
    tot_roots=0
    for i in range(N_blocks):
     N_roots.append(int(outA[Aline + 13 + counter].split()[2])) #number of roots per block
     multiplicities.append(int(outA[Aline + 10 + counter].split()[2])) #multiplicity of each block 
     tot_roots += int(outA[Aline+ 13 +counter].split()[2]) 
     counter += 6 + N_roots[i] 


    if ( method == 'CASSCF') or ( method == 'QD-NEVPT2-diag'):

     det_block_A = []
     for line_number,line in enumerate(outA):
         if 'Spin-Determinant CI Printing' in line:
             det_block_A.append(line_number+4) #starting output determinant for each block 
 
     if basenameB is not None: 
      det_block_B = []
      for line_number,line in enumerate(outB):
         if 'Spin-Determinant CI Printing' in line:
             det_block_B.append(line_number+4) #starting output determinant for each block    
     else:
      det_block_B = None   


    elif method=='QD-NEVPT2':
     
     NEV_block = 0
     det_block_A = []
     for line_number,line in enumerate(outA):
         if 'QD-NEVPT2 Results' in line:
             NEV_block = 1
         if (NEV_block == 1) and ('ROOT = 0' in line):   
             det_block_A.append(line_number+3)
         if (NEV_block == 1) and ('QD-NEVPT2 TOTAL ENERGIES' in line):    
             break
     if basenameB is not None:
       NEV_block = 0
       det_block_B = []
       for line_number,line in enumerate(outB):
           if 'QD-NEVPT2 Results' in line:
               NEV_block = 1
           if (NEV_block == 1) and ('ROOT = 0' in line): 
               det_block_B.append(line_number+3)
           if (NEV_block == 1) and ('QD-NEVPT2 TOTAL ENERGIES' in line):
               break      

     else:
      det_block_B = None   

    ndet=[]
    for i in range(N_blocks):
     fline=det_block_A[i]
     while True:
       fline+=1
       line=outA[fline]
       if line == "\n":
        break
     ndet.append(fline-det_block_A[i])  #number of determinants per block

    # Store information in dictionary

    calc_info = {
            'N_blocks' : N_blocks,
            'N_roots' : N_roots,
            'ndet' : ndet,
            'det_block_a' : det_block_A,
            'det_block_b' : det_block_B,
            'multiplicities' : multiplicities
            }


    return calc_info


def get_det_from_orca_output(iline,ndet,N_roots,basename,detfile,NAO,method,path_calc):

    out=open(f'{os.path.join(path_calc,basename)}.out').readlines()
    
    for line_number,line in enumerate(out):
        if 'Determined orbital ranges:' in line:
            Aline=line_number
            break

    #get information about active space
    N_internal=int(out[Aline+1].replace("("," ").replace("-"," ").split()[3])
 
    N_active=int(out[Aline+2].replace("("," ").replace("-"," ").split()[3])

    N_external=int(out[Aline+3].replace("("," ").replace("-"," ").split()[3])


    #fill ci_coeff with determinant information from ORCA output    
    fline=iline+ndet  
    ci_coeff=[]

    for i in range(iline,fline):
      a=[]
      occ=(out[i].split()[0]).replace("[","").replace("]","").replace("u","a").replace("d","b").replace("0","e").replace("2","d")
      if N_internal != 0:
        for j in range(0,N_internal):
         occ="d"+occ   
      if N_external != 0:
        for j in range(0,N_external):
         occ=occ+"e"   
      counter=0
      a.append(occ)
      for j in range(N_roots):
          a.append(out[i+counter].split()[1])
          if ( method == 'CASSCF') or (method == 'QD-NEVPT2-diag'):
            counter+=ndet+3
          elif method=='QD-NEVPT2':
            counter+=ndet+9  
      ci_coeff.append(a)    

    string ='%i %i %i\n' %(N_roots,NAO,ndet)
    for i in range(ndet):
      string+='%s ' % (ci_coeff[i][0])  
      for j in range(N_roots):
         string+='%s ' % (ci_coeff[i][j+1])
      string+='\n'
    writefile(detfile,string)


def print_info(N_blocks, N_roots, N_det, multiplicities):

      tot_roots=0
      SOC_dim=0
      string='Calculation info \n \n'
      string+='Number of blocks = %s \n \n' % (N_blocks)
      for i in range(N_blocks):
          string+='Block_%s: \n' % (i+1)
          string+='Multiplicity = %s \n' % (multiplicities[i])
          string+='Number of roots = %s \n' % (N_roots[i])
          string+='Number of determinants = %s \n \n' % (N_det[i])
      for i in N_roots:
          tot_roots+=i
      string+='Size of the overlap matrix Block_1 x ... x Block_N = %i' % (tot_roots)          
      for i in range(N_blocks):
          SOC_dim+=int(N_roots[i])*int(multiplicities[i])
     
      info_file=os.path.join(path_calc,'info.txt')
      writefile(info_file,string) 
      return SOC_dim



def get_energies_SOC(filename,out_file):

    f=open(filename).readlines()

    en_vec=[]
    for i in f:
        en_vec.append(float(i))
 

    en=[]
    string=''
    for i in range(len(en_vec)):
         h=[]
         prev=i
         nex=len(en_vec)-1-i
         for j in range(prev):
           h.append(0.0)
           string+='0.0 '
         h.append(float(en_vec[i])) #! no conversion
         string+='%s ' % (float(en_vec[i])*2.1947463136314e+5)
         for j in range(nex):
           h.append(0.0)
           string+='0.0 '
         en.append(h)
         string += '\n'

    writefile(out_file,string)
    return en
################################################################


def is_ascending(lst):
    return lst == sorted(lst)

def get_spinfree_en(method, N_roots, ndet, det_block, basename, path):
    out=open(f'{os.path.join(path,basename)}.out').readlines()

    spinfree_en=[]

    if method == 'CASSCF':
        for count_i, i in enumerate(det_block):
            for j in range(N_roots[count_i]):
                spinfree_en.append(float(out[i+(ndet[count_i]+3)*j-2].split()[3]))


    if method == 'QD-NEVPT2-diag' or method == 'QD-NEVPT2':
        flag = 0
        for line in out:
            if 'QD-NEVPT2 Results' in line:
                flag = 1
            if 'QD-NEVPT2 TOTAL ENERGIES' in line:
                flag = 0
                break
            if (flag == 1) and ('Total Energy (E0+dE)' in line):
                spinfree_en.append(float(line.split()[6]))


    #reverse order in array from lowest mult to highest: Q,T,S -> S,T,Q
    split_block=[]
    counter = -1
    for block in range(len(N_roots)):
        current_mult = []
        for root in range(N_roots[block]):
            counter += 1
            current_mult.append(spinfree_en[counter])
        split_block.append(current_mult)
    split_block = split_block[::-1]
    spinfree_en = sum(split_block, [])
    spinfree_en = np.array(spinfree_en, dtype=np.float128)



    spinfree_en *= 2.1947463136314e+5
    spinfree_en_rescaled = (spinfree_en-spinfree_en[0]) 

    return spinfree_en, spinfree_en_rescaled
        




def read_matrix(name, path):
    
    matrix = np.matrix(np.loadtxt(os.path.join(path,name), dtype=np.float128))

    return matrix

def read_complex_matrix(name_real,name_imag, path_real,path_imag):

    matrix_real = np.matrix(np.loadtxt(os.path.join(path_real,name_real), dtype=np.float128))
  
    matrix_imag = np.matrix(np.loadtxt(os.path.join(path_imag,name_imag), dtype=np.float128))
   
    matrix = np.matrix(matrix_real, dtype = np.complex128) + 1j*np.matrix(matrix_imag, dtype = np.complex128)

    return matrix
    
def read_array(name,path):

    array = np.loadtxt(os.path.join(path,name), dtype=np.float128)

    return array 

#todo: change name to print_array
def print_en(eig_val,name,path) -> None:

    np.savetxt(os.path.join(path,f'{name}'), eig_val, fmt='%.18e') 







def print_matrix(matrix, type_matrix, name, path) -> None:
    
    if type_matrix == 'complex':
      np.savetxt(os.path.join(path,f'{name}.txt'), matrix, fmt='%.18e')
      np.savetxt(os.path.join(path,f'{name}_real.txt'), matrix.real, fmt='%.18e')
      np.savetxt(os.path.join(path,f'{name}_imag.txt'), matrix.imag, fmt='%.18e')
    elif type_matrix == 'real':
      np.savetxt(os.path.join(path,f'{name}.txt'), matrix.real, fmt='%.18e')  


def clean(path_calc, N_blocks) -> None:
    
 if os.path.exists(os.path.join(path_calc,'mo_a')):
    os.remove(os.path.join(path_calc,'mo_a'))

 if os.path.exists(os.path.join(path_calc,'mo_b')):
    os.remove(os.path.join(path_calc,'mo_b'))

 if os.path.exists(os.path.join(path_calc,'AO_overl.mixed')):
    os.remove(os.path.join(path_calc,'AO_overl.mixed'))

 for block in range(N_blocks):
   if os.path.exists(os.path.join(path_calc,f'block_{block+1}','memlog')):
      os.remove(os.path.join(path_calc,f'block_{block+1}','memlog'))
   if os.path.exists(os.path.join(path_calc,f'block_{block+1}','det_a')):
      os.remove(os.path.join(path_calc,f'block_{block+1}','det_a'))
   if os.path.exists(os.path.join(path_calc,f'block_{block+1}','det_b')):
      os.remove(os.path.join(path_calc,f'block_{block+1}','det_b'))   

def read_input(path_calc, inp, overrides=None):

 # Check input
 input_path = os.path.abspath(os.path.join(path_calc, inp))
 if not os.path.isfile(input_path):
     raise FileNotFoundError(f"Input file '{inp}' not found in directory '{path_calc}'.")

 # Initialize the parser
 config = configparser.ConfigParser()

 # Set default values for parameters 
 config['DEFAULT'] = {
    #Control section
    'calculation' : 'overlap', # overlap, H_grad, single_point, root_tracking, train_nn, sharc_nn, HT_analysis
    'method' : 'CASSCF', # Method can be CASSCF, QD-NEVPT2, QD-NEVPT2-diag
    'nproc' : '1', # number of processors
    'base_folder' : 'current_folder', # If 'current_folder' the calculation is expected to be run inside the calculation folder, otherwise full path has to be provided
    'eq_dir' : '0_0', # Equilibrium folder
    'dof_dir' : 'dof.txt', # List degrees of freedom to compute
    'disp_dir': 'positive negative', # Diplaced folders
    'basename_a' : 'geom1',
    'basename_b' : 'geom2',
    'geom_file' : 'geo.xyz', # Name of the geometry xyz file
    'printlevel' : '0', # Print warnings
    'orca_path' : '/home/lorenzo/pkgs/orca', # ORCA path
    'wfoverlap_path' : '/home/lorenzo/Desktop/WFoverlap/wfoverlap-master/wfoverlap/source', # WFOverlap path
    'wf_memory' : '1000', # in MB
    'molforge_path' : '/home/lorenzo/pkgs/MolForge_branch3_B/MolForge-Hdyn', # Molforge path
    'spainn_interface' : 'no', # Write files for NN training
    'save_to_database' : 'no', # Save results in ASE database
    'save_to_socs_database': 'no', # Save good socs (large ov with global_root_tracking) results in separate ASE database. (usless now (?))
    'socs_database' : './database_socs.db', # Save good elements (large ov with global_root_tracking) results in separate ASE database. Active with calculation root_tracking
    'database' : './database.db', # Database full path
    'save_ci_vectors' : 'no', # Save CI vectors in database
    'db_metadata' : '{"n_singlets": 4, "phasecorrected": true}', # Custom metadata for database
    'db_metadata_units' : '{"energy": "Hartree", "forces": "Hartree/Bohr", "socs": "Hartree", "rmes" : "1", "nacs": "1", "smooth_nacs": "1"}', # Units metadata
    'clean' : 'yes', # Clean files after run
    #root-tracking section
    'select_ref' : 'no', #if no, the ref is internally extracted. If yes, the ref is specified in target_wfc_basename and target_wfc_path
    'thr_ref' : '0.95', #threshold for root-tracking VS reference. Wrt the |S|^2
    'thr_cycle' : '0.95', #threshold for root-tracking inside cycle. Wrt to |S|^2
    'n_tracking_cycles' : 4, #number of root-tracking cycles
    'thr_en_database' : 0, #upper limit of accepted GS-SOC energies to store in socs_database in Ha
    'n_swap' : 1, # number of swap while reorder CI vectors
    'n_seeds' : 1, # number of seeds while reorder CI vectors
    'allowed_bad_swap_ref' : 0, #allowed number of diagonal elements of |S|^2 to deviate from the threshold wrt ref
    'allowed_bad_swap' : 0, #allowed number of diagonal elements of |S|^2 to deviate from the threshold
    'keep_untracked_stuctures' : 'no', #if yes, the untracked structures are anyway added to the database
    'global_root_tracking' : 'no', #enable tracking of roots wrt target wafefunction
    'global_phase_tracking' : 'no', #enable tracking of phase wrt target wafefunction
    'target_wfc_path' : '..', #path to the output that contains the target wavefunction
    'target_wfc_basename' : 'target_wfc', #basename of the target wfc
    'remove_root' : 'None', # define the root index in spinfree notation to be removed from saved properties wrt QTS. Has to be the last root of a specific multiplet.
    #Gradients and Overlaps section
    'step' : '0.001', # in Ang     
    'differentiation_type' : 'two-points', #two-points or polyfit
    'b_dir' : '0 0 1',#Direction of the external magnetic field
    'b_mod' : '0.0', # External magnetic field module in Tesla
    'nacs' : 'yes', # If no, only forces and energies in output
    'nacs_type': 'full_ov', # full_ov or det_ov. Decide if the overlap is computed with the full overlap matrix, or only with CI determinants vector product.
    'nacs_representation': 'spinfree', #spinfree or soc. Keep nacs at spinfree representation or expand in soc format
    'wf_ortho' : 'renormalized', #use different overlap matreces: overlap, renormalized, ortho
    'soc_der' : 'yes', #Add contribution from derivatives of SOC
    'socs_parsing' : '2', #To increase accuracy. 0: from printed H_soc; 1: from non-zero matrix elements; 2: rebuilt from reduced SOCs elements
    'ov_phase_correction' : 'no', # calculate U* S U instead of U* U
    'degeneracy_thresh' : '1e-5', # in cm-1
    #NN training section
    'properties' : 'en_forc', #properties to train: energy (en), energies and forces (en_forc), socs (socs), nacs (nacs)
    'representation' : 'painn', #representation: painn or schnet
    'torch_precision' : 'medium', #precision for GPU training
    'n_atom_basis' : '128', #number of atomwise features
    'cutoff' : '5.0', # cosine cutoff
    'n_interactions' : '3', #number of interaction layers
    'n_layers' : '3',
    'n_hidden' : 'None', #none: use the default schnet approac. 
    'basis_rep' : 'gaussian', # basis representation: gaussian or bessel 
    'rbf_size' : '20', #size of radial basis functions (rbf)
    'en_train_dir' : './train_en', #directory where to store the model for energies
    'en_forces_train_dir' : './train_en_forc', #directory where to store the model for energies and forces
    'en_forces_rmes_train_dir' : './train_en_forc_rmes', #directory where to store the model for energies, forces, and RMES
    'en_forces_socs_train_dir' : './train_en_forc_socs', #directory where to store the model for energies, forces, and socs
    'en_socs_train_dir' : './train_en_socs', #directory where to store the model for energies and socs
    'rmes_train_dir' : './train_rmes', #directory where to store the model for  RMES
    'socs_train_dir' : './train_socs', #directory where to store the model for soc
    'nacs_train_dir' : './train_nacs', #directory where to store the model for nacs
    'batch_size' : '10', #batch size
    'train_split' : '0.7', #percentage of training points
    'val_split' : '0.2', #percentage of validation points
    'en_loss_weight' : '0.01', #percentage of energy weight in en_forc training
    'epochs' : '100', # number of epochs
    'offset' : 'yes', #remove energy offset
    'remove_atom_ref' : 'no', #remove atomrefs,
    'inference' : 'yes', #plot the trained data and save the data in the module directory. If 'only', no tranining is performed but only inference.
    #NN-NAMD section
    'traj_path' : '...', #path to the running trajectory
    'active_learning' : 'yes', # perform active learning instead of nn-MD
    'models_al' : 'path1 path2', #path to models for the active learning
    'model_MD' : 'path', # path to model for nn-MD
    'input_sharc' : './input_sharc', # path to sharc input
    'eq_geo' : './geo_eq.xyz', #path to equilibrium geo
    'nn_states' : '0 0 0 0 0', #number of roots per mult: S, D, T, Quartet, Quintet. Has to be consistent with remove_root.
    'en_th' : '0.001', #active learning energy threshold
    'smooth_nacs' : 'yes', # nacs are obtained from PES curvature
    'properties_nn' : 'energy forces socs', #properties to load from DB: energy forces nacs socs
    #High-throughput section
    'HT_folder' : 'current_folder' #folder where the .out files to process are stored
 }
    
 # Read input with fictitious Section key
 try:
     with open(input_path,'r') as file:
         content = file.read()
     content = '[DEFAULT_SECTION]\n' + content
     config.read_file(StringIO(content))
 except Exception as e:
     raise ValueError(f"Error reading input file: {e}")

 # Prepare a dictionary to hold the input
 input_dict = {key: config.get('DEFAULT_SECTION', key) for key in config['DEFAULT_SECTION']}

 # Apply override if provided
 if overrides:
     for key, value in overrides.items():
         if key in input_dict:
             input_dict[key] = value
         else:
             raise KeyError(f"Key '{key}' not found in input parameters.")
 
 return input_dict







