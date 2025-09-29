# src/compute_gradients.py

import numpy as np
from external_programs import *
from utils import *
from calculations import *
from spainn_interface import *

def H_grad(eig_val_a, eig_vec_a, input_dict, H_soc_dim, path_eq, disp_dir, dof_dir, base_folder):

    step = input_dict['step']
    differentiation_type = input_dict['differentiation_type']

    #Get calculation information from equilibrium calculation
    calc_info = get_info_det_from_orca_output(
            input_dict['basename_a'],
            None,
            input_dict['method'],
            None,
            path_eq)


    if input_dict['nacs'] == 'yes':
 

        soc_der = input_dict['soc_der']


        ovspinfree_positive = collect_ovspinfree(
                H_soc_dim,
                input_dict['nacs_type'],
                input_dict['method'],
                disp_dir[0], 
                dof_dir, 
                base_folder)
        ovspinfree_negative = collect_ovspinfree(
                H_soc_dim, 
                input_dict['nacs_type'],
                input_dict['method'],
                disp_dir[1], 
                dof_dir, 
                base_folder)
        ovrotsoc_positive = collect_ov_rot_soc(
                H_soc_dim, 
                disp_dir[0], 
                dof_dir, 
                base_folder)
        ovrotsoc_negative = collect_ov_rot_soc(
                H_soc_dim, 
                disp_dir[1], 
                dof_dir, 
                base_folder)



        en_grad = get_en_grad(H_soc_dim, path_eq, disp_dir, dof_dir, base_folder, 'soc_en.txt', step, differentiation_type)
 
        nacs_spinfree = differentiate_array(ovspinfree_positive,ovspinfree_negative,step,differentiation_type)
        



        k_so       = spinfree2soc_array(nacs_spinfree,eig_vec_a)
        k_u        = differentiate_array(ovrotsoc_positive,ovrotsoc_negative,step,differentiation_type)
        print_H_grad(soc_der, k_so, k_u, en_grad, eig_val_a, H_soc_dim, step, disp_dir, dof_dir, base_folder)

                

    if input_dict['spainn_interface'] == 'yes':

        #Get size of spinfree space
        spinfree_dim=0
        for i in calc_info['N_roots']:
            spinfree_dim += i

        #Get spinfree gradients 
        en_grad = get_en_grad(spinfree_dim, path_eq, disp_dir, dof_dir, base_folder, 'spinfree_en.txt', step, differentiation_type)


        #Convert gradients into spainn forces database format [N_atoms, N_states, R]
        forces = grad2spainn(en_grad)
        print_matrix(forces, 'real', 'forces', base_folder)

        if input_dict['nacs'] == 'yes':
        
                if input_dict['soc_der'] == 'yes':

                    nacs_soc_contribution = soc2spinfree_array(k_u, eig_vec_a)
                    nacs =  nacs_spinfree + nacs_soc_contribution
                else:
                    nacs =  nacs_spinfree

                nacs_spainn, n_nacs_couplings = nacs2spainn(
                        nacs, 
                        calc_info,
                        input_dict['nacs_representation'])

                if input_dict['printlevel'] == '1':
                    print_matrix(np.matrix(nacs_spainn), 'complex', 'nacs', base_folder)



        #Print soc elements for training. The RME are already printed when building H_soc
        #
        # For now, both soc elements and RME are stored for comparison. In the future only RME will be stored...(TO DO)
        #

        #Read real and imag soc matrix in ORCA format
 
        H_soc_orca_real = read_matrix('H_soc_real.txt', path_eq)
        H_soc_orca_imag = read_matrix('H_soc_imag.txt', path_eq)
 
        #convert in SHARC format
 
        H_soc_sharc_real = orca2sharc_matrix(
                H_soc_orca_real, 
                calc_info['multiplicities'], 
                calc_info['N_roots'],
                'soc')
 
        H_soc_sharc_imag = orca2sharc_matrix(
                H_soc_orca_imag,
                calc_info['multiplicities'],
                calc_info['N_roots'],
                'soc')
 
        #print the matrices (maybe optional...)
 
        print_matrix(
                H_soc_sharc_real, 
                'real', 
                'H_soc_real_sharc', 
                path_eq)
        
        print_matrix(
                H_soc_sharc_imag, 
                'real', 
                'H_soc_imag_sharc',
                path_eq)
 
        #define indices to remove from soc selection rules
 
        index_to_remove = selection_rules_soc(calc_info['multiplicities'],calc_info['N_roots'])
 
 
        #remove elements from soc matreces
 
        placeholder = 'REMOVED'
 
        # real part
        modified_matrix_real, removed_values = remove_elements(
                H_soc_sharc_real, 
                index_to_remove, 
                placeholder)
 
        #imag part
        modified_matrix_imag, removed_values = remove_elements(
                H_soc_sharc_imag,
                index_to_remove, 
                placeholder)
 
        #Flatten the matrix
 
        flattened_array_real = flatten_matrix(modified_matrix_real,placeholder)
        flattened_array_imag = flatten_matrix(modified_matrix_imag,placeholder)
 
 
        #stack the arrays together real-imag
 
        array_to_train =  np.hstack((flattened_array_real, flattened_array_imag))
 
        #print the array
 
        print_en(array_to_train,'soc_elements.txt',path_eq)

        if input_dict['save_to_database'] == 'yes':

            #All functions from ASE_database have to be imported separately
            # the 'import *' doesn't work inside an if statement

            from ASE_database import check_ase_database
            from ASE_database import create_database
            from ASE_database import update_database_metadata
            from ASE_database import update_database_properties
            from ASE_database import read_geom
            from ASE_database import read_energies
            from ASE_database import read_forces
            from ASE_database import read_socs
            from ASE_database import read_rmes
            from ASE_database import read_nacs
         

            #check if database exists. If not create
            is_db = check_ase_database(input_dict['database'])

            if is_db == False:
                create_database(input_dict['db_metadata_units'],input_dict['database'])

            #Add custom metadata
            update_database_metadata(
                    input_dict['db_metadata'],
                    input_dict['database'])
                
                
            #read geometry
            geo = read_geom(input_dict['geom_file'],path_eq)

            #read energies
            energies = read_energies('spinfree_en.txt',path_eq)

            #read forces
            forces = read_forces(
                    calc_info['multiplicities'], 
                    calc_info['N_roots'], 
                    'forces.txt', 
                    base_folder)

            #read socs
            socs = read_socs('soc_elements.txt', path_eq)
             

            rmes, rmes_idx = read_rmes('RME.txt',
                         'RME_idx.txt',
                          path_eq)


            socs = np.array([rmes.flatten()])

            #read nacs.
            nacs_real, nacs_imag = read_nacs(nacs_spainn, n_nacs_couplings)


            #update database
            update_database_properties(
                    geo,
                    energies,
                    forces,
                    nacs_real,
                    socs,
                    rmes,
                    input_dict['database'])
            




def database_single_point(input_dict , path_eq):

    if input_dict['save_to_database'] == 'yes':

        
        #All functions from ASE_database have to be imported separately
        # the 'import *' doesn't work inside an if statement

        from ASE_database import check_ase_database
        from ASE_database import create_database
        from ASE_database import update_database_metadata
        from ASE_database import update_database_properties
        from ASE_database import read_geom
        from ASE_database import read_energies
        from ASE_database import read_forces
        from ASE_database import read_socs
        from ASE_database import read_rmes
        from ASE_database import read_nacs

        #First, extract calc information and build soc_elements

        #Get calculation information from equilibrium calculation
        calc_info = get_info_det_from_orca_output(
                input_dict['basename_a'],
                None,
                input_dict['method'],
                None,
                path_eq)
 

        #Now fill the database:

        #check if database exists. If not create
        is_db = check_ase_database(input_dict['database'])

        if is_db == False:
            create_database(input_dict['db_metadata_units'],input_dict['database'])

        #Add custom metadata
        update_database_metadata(
                input_dict['db_metadata'],
                input_dict['database'])


        #read geometry
        geo = read_geom(input_dict['geom_file'],path_eq)

        #read spin-free energies
        energies = read_energies('spinfree_en.txt',path_eq)
        energies = remove_root_en(energies, calc_info, input_dict)

        #read soc energies
        soc_energies = read_energies('soc_en.txt',path_eq)

         
        #read RMEs
        rmes, rmes_idx = read_rmes('RME.txt', 
                         'RME_idx.txt',
                          path_eq)
        rmes, rmes_idx = remove_root_RMES(rmes, rmes_idx, calc_info, input_dict)
        #print the new RME_idx where modified roots (if required)
        #this file is read by spainn during the dynamics
        print_matrix(np.matrix(rmes_idx[0]), 'real', 'RME_idx_NN', path_eq) 


        #Fill forces with zeros
        n_atoms = len(geo.positions)
        n_states = len(energies[0])
        forces = np.zeros((n_atoms,n_states,3), dtype=np.float64)
        
        #extract CI vectors
        if input_dict['save_ci_vectors'] == 'yes':

            ci_vec = get_CI_vec(calc_info, input_dict['basename_a'], input_dict['method'], path_eq)
            ci_vec = remove_root_CI(ci_vec,calc_info, input_dict)
            ci_vec = CI2array(ci_vec)

        else:

            ci_vec = None


        #the rmes are passed as long vector as soc quantity
        socs = np.array([rmes.flatten()])
       

        #update database
        update_database_properties(
                geo,
                energies,
                forces,
                None,
                socs,
                rmes,
                rmes_idx,
                ci_vec,
                soc_energies,
                0,  #value for root_tracking
                input_dict['database'])

        
    return None




def root_tracking_db(input_dict , path_eq):

    from ASE_database import db2array
    from ASE_database import atom2array
    from ASE_database import check_ase_database
    from ASE_database import create_database
    from ASE_database import update_database_metadata
    from ASE_database import update_database_properties

    geo = atom2array(input_dict)

    energies = db2array('energy', input_dict)

    forces = db2array('forces', input_dict)

    rmes = db2array('rmes', input_dict)

    rmes_idx = db2array('rmes_idx', input_dict)

    ci_vec = db2array('ci_vec', input_dict)

    soc_energy = db2array('soc_energy', input_dict)

    root_flag = db2array('root_tracking', input_dict)

    db_size = len(root_flag)



    #extract reference CI vector

    #Get calculation information from ref calculation
    calc_info = get_info_det_from_orca_output(
            input_dict['target_wfc_basename'],
            None,
            input_dict['method'],
            None,
            input_dict['target_wfc_path'])

    #get roots from the nn_states flag (this is already consistent with remove_root)
    roots = np.array(input_dict['nn_states'].split(),dtype=int)[::-1]
    roots = roots[roots != 0] #remove zeros

    #get multiplicities
    mult = calc_info['multiplicities']
    
    thr_ref = float(input_dict['thr_ref'])
    thr_cycle = float(input_dict['thr_cycle'])
    n_correction_cycles = int(input_dict['n_tracking_cycles'])
    thr_en_database = float(input_dict['thr_en_database'])
    n_swap = int(input_dict['n_swap'])
    n_seeds = int(input_dict['n_seeds'])
    allowed_bad_swap = int(input_dict['allowed_bad_swap'])
    allowed_bad_swap_ref = int(input_dict['allowed_bad_swap_ref'])
    keep_untracked_stuctures = input_dict['keep_untracked_stuctures']

    if input_dict['select_ref'] == 'yes':

        ref_ci_vec = get_CI_vec(calc_info, input_dict['target_wfc_basename'], input_dict['method'], input_dict['target_wfc_path'])
        ref_ci_vec = remove_root_CI(ref_ci_vec,calc_info, input_dict)
        ref_ci_vec = CI2array(ref_ci_vec)



    elif input_dict['select_ref'] == 'no':

        #get ref internally
        best_ref=[]
        best_n_flags=[]
        previous_already_screened_best=[]
        for seed in range(n_seeds):
                best_mol=0
                best_target=0
                already_screened_best=[]
                for mol1 in range(db_size):
                    target=0
                    already_screened=[]
                    for mol2 in range(db_size):
                        if mol2 not in previous_already_screened_best:

                            _, _, bad_diagonal_flag = CI_overlap(ci_vec[mol1], ci_vec[mol2], roots, thr_ref, n_swap, allowed_bad_swap_ref)
                            if bad_diagonal_flag==0:
                               target += 1
                               already_screened.append(mol2)
                    if target > best_target:
                        best_target = target
                        best_mol = mol1
                        already_screened_best=already_screened
                best_ref.append(best_mol)    
                best_n_flags.append(already_screened_best)
                previous_already_screened_best.extend(already_screened_best)
       
                print(best_ref)
                print(len(already_screened_best))

        ref_ci_vec = ci_vec[best_mol]
    
    for idx_seed, seed in enumerate(best_ref):
        print('seed cycle:', idx_seed)
        print('best_target =', best_n_flags[idx_seed],' for molecule', seed )
        print('assign ref to ',seed)
        print('N elements in the db:', db_size)
        print('thr_ref:', thr_ref)
        print('thr_cycle:', thr_cycle)
        ref_ci_vec=ci_vec[seed]
        #compare all with ref
        ref_mol=[] #new
        for mol in range(db_size):
            if root_flag[mol] == 0:
                swap_idx_sf, phase, bad_diagonal_flag = CI_overlap(ref_ci_vec, ci_vec[mol], roots, thr_ref, n_swap, allowed_bad_swap_ref) #compute <A|B>, A=ref, B=bad
                root_flag[mol], energies[mol], ci_vec[mol], rmes[mol], rmes_idx[mol] = reorder_all(root_flag[mol], 
                                                                                                   energies[mol], 
                                                                                                   ci_vec[mol], 
                                                                                                   rmes[mol],
                                                                                                   rmes_idx[mol],
                                                                                                   swap_idx_sf,
                                                                                                   phase,
                                                                                                   bad_diagonal_flag,
                                                                                                   roots,
                                                                                                   mult)
                if root_flag[mol]==1: #new
                    ref_mol.append(mol) #new
 
        print('N root_flag=1 after reference comparison:', np.count_nonzero(root_flag == 1))        
        #compare all root_flag = 0 with all root_flag = 1
 
        for n in range(n_correction_cycles):
 
            next_ref=[] #new
 
            for mol1 in range(db_size):
  
                if root_flag[mol1] == 0:
  
                   # for mol2 in range(db_size):
                    for mol2 in ref_mol: #new
  
                        if root_flag[mol2] == 1:
  
                            swap_idx_sf, phase, bad_diagonal_flag = CI_overlap(ci_vec[mol2], ci_vec[mol1], roots, thr_cycle, n_swap, allowed_bad_swap) #compute <A|B>, A=good, B=bad
                            root_flag[mol1], energies[mol1], ci_vec[mol1], rmes[mol1], rmes_idx[mol1] = reorder_all(root_flag[mol1],
                                                                                                               energies[mol1],
                                                                                                               ci_vec[mol1],
                                                                                                               rmes[mol1],
                                                                                                               rmes_idx[mol1],
                                                                                                               swap_idx_sf,
                                                                                                               phase,
                                                                                                               bad_diagonal_flag,
                                                                                                               roots,
                                                                                                               mult)
                        if root_flag[mol1] == 1:
 
                            next_ref.append(mol1) #new
                             
                            break # stop once it’s successfully tracked
 
            ref_mol=next_ref #new            
  
            print(f'N root_flag=1 after cycle {n}:', np.count_nonzero(root_flag == 1))



    #discard energies above thr_en_database
    count = 0
    for mol in range(db_size):

        if soc_energy[mol][0][0] > thr_en_database:

            root_flag[mol] = 0
            count+=1
    
    print('thr_en_database:', thr_en_database,' Ha')
    print('Discarded structures above thr:', count)
    print(f'N total root_flag=1:', np.count_nonzero(root_flag == 1))

    #Now fill the database:
    #check if database exists. If yes delete it
    is_db = check_ase_database(input_dict['socs_database'])      

    if is_db == True:
        os.remove(input_dict['socs_database'])

    #create new database
    create_database(input_dict['db_metadata_units'],input_dict['socs_database'])

    #Add custom metadata
    update_database_metadata(
            input_dict['db_metadata'],
            input_dict['socs_database'])

    #extract indeces of good structures
    if keep_untracked_stuctures=='yes':
        tracked = np.arange(len(root_flag))
        print('Structures with root_flag=0 are also added to the database')
    else:    
        tracked = np.where(root_flag == 1)[0]

    for mol in tracked:
         update_database_properties(
                 geo[mol],
                 energies[mol],
                 forces[mol],
                 None,
                 np.array([rmes[mol].flatten()]),
                 rmes[mol],
                 rmes_idx[mol],
                 ci_vec[mol],
                 soc_energy[mol],
                 1,
                 input_dict['socs_database'])

        
    return None


def compute_equilibrium(input_dict, path_eq):

    calc_info = get_info_det_from_orca_output(
            input_dict['basename_a'],
            None,
            input_dict['method'],
            None,
            path_eq)


    # Get size of H_soc matrix and phase_a
    H_soc_dim=0
    for roots, mult in zip(calc_info['N_roots'],calc_info['multiplicities']):
        H_soc_dim+=roots*mult
    phase_a=[1.0]*H_soc_dim

    # Get spinfree energies
    spinfree_en, spinfree_en_rescaled = get_spinfree_en(input_dict['method'], calc_info['N_roots'], calc_info['ndet'], calc_info['det_block_a'], input_dict['basename_a'],path_eq)

    # Get H_soc equilibrium
    eig_val_a, eig_val_a_rescaled, _ , _ , eig_vec_a , H_soc =  get_H_soc(
            H_soc_dim,
            calc_info,
            input_dict['basename_a'],
            path_eq,
            input_dict['b_mod'],
            input_dict['b_dir'],
            phase_a,
            input_dict['method'],
            input_dict['socs_parsing'],
            spinfree_en,
            [],
            'yes') #print RME


    print_en(eig_val_a,'soc_en.txt', path_eq)
    print_en(spinfree_en,'spinfree_en.txt', path_eq)
    print_en(eig_val_a_rescaled,'soc_en_rescaled.txt', path_eq)
    print_en(spinfree_en_rescaled,'spinfree_en_rescaled.txt', path_eq)
    print_matrix(H_soc,'complex','H_soc',path_eq)


    #For now, the code compute nacs only at CASSCF method. If nacs = 'yes' and method != 'CASSCF', CASSCF properties have to be computed but not printed
    if (input_dict['nacs'] == 'yes') and (input_dict['method'] != 'CASSCF'):
                 
            calc_info = get_info_det_from_orca_output(
                    input_dict['basename_a'],
                    None,
                    'CASSCF',
                    None,
                    path_eq)
  
   
            # Get spinfree energies
            spinfree_en_CAS, _ = get_spinfree_en('CASSCF' , calc_info['N_roots'], calc_info['ndet'], calc_info['det_block_a'], input_dict['basename_a'],path_eq)
  
            # Get H_soc equilibrium
            _ , _ , _ , _ , eig_vec_a_CAS , _ =  get_H_soc(
                    H_soc_dim,
                    calc_info,
                    input_dict['basename_a'],
                    path_eq,
                    input_dict['b_mod'],
                    input_dict['b_dir'],
                    phase_a,
                    'CASSCF',
                    input_dict['socs_parsing'],
                    spinfree_en_CAS,
                    [],
                    'no') #no print RME
    
    else:
            
            eig_vec_a_CAS = eig_vec_a 



    return eig_val_a_rescaled, eig_vec_a, eig_vec_a_CAS, H_soc_dim




def compute_dof(eig_val_a, eig_vec_a, eig_vec_a_CAS, input_dict, path_calc, path_eq):

    # Get atom orbitals overlap matrix and MOs
    if input_dict['nacs'] == 'yes':
        NAO = get_AO_MOs_from_gbw(
                input_dict['basename_a'],
                input_dict['basename_b'], 
                input_dict['orca_path'], 
                path_calc,
                path_eq)

    # Extract determinant info
    calc_info = get_info_det_from_orca_output(
            input_dict['basename_a'],
            input_dict['basename_b'],
            input_dict['method'],
            path_calc,
            path_eq)


    #get wfc overlap with only determinants
    #this is mandatory for root tracking and optional for nacs with only CI vectors
    #First with CAS
    phase_b_det_CAS, phase_b_det_CAS_sf, ov_spinfree_det_CAS , swap_idx_det_CAS, swap_idx_sf_det_CAS, wfc_det_CAS_a, wfc_det_CAS_b, _ = get_det_overlap(
            calc_info,
            input_dict['basename_a'], 
            input_dict['basename_b'],
            'CASSCF',
            path_calc,
            path_eq,
            'yes', #enable printing
            'None')

    #if method != CAS, also at QD-NEVPT2
    if input_dict['method'] != 'CASSCF':
     phase_b_det_NEV, phase_b_det_NEV_sf , ov_spinfree_det_NEV , swap_idx_det_NEV, swap_idx_sf_det_NEV, wfc_det_NEV_a, wfc_det_NEV_b, _ =  get_det_overlap(
                calc_info,
                input_dict['basename_a'],
                input_dict['basename_b'],
                input_dict['method'],
                path_calc,
                path_eq,
                'yes', #enable printing
                'None')

    # Get size of H_soc matrix
    H_soc_dim=0
    for roots, mult in zip(calc_info['N_roots'],calc_info['multiplicities']):
        H_soc_dim+=roots*mult
    


    # Get spin-free overlap matrices
    if input_dict['nacs'] == 'yes':

        if input_dict['method']!='QD-NEVPT2':

            for block in range(calc_info['N_blocks']):
                get_spinfree_ovl(
                        input_dict['basename_a'], 
                        input_dict['basename_b'], 
                        block, 
                        NAO, 
                        calc_info, 
                        input_dict['wfoverlap_path'], 
                        input_dict['wf_memory'],
                        input_dict['method'],
                        path_calc,
                        path_eq)
            
            phase_b, ov_spinfree , swap_idx, swap_idx_sf = extract_overlap_matrix(
                    calc_info['N_blocks'],
                    calc_info['N_roots'],
                    calc_info['multiplicities'],
                    input_dict['wf_ortho'],
                    input_dict['printlevel'],
                    path_calc)
       
    #if overlaps are not computed fill the phase vector with 1
    elif input_dict['nacs'] == 'no':
        phase_b = np.ones(H_soc_dim)



    # Clean folder    
    if input_dict['clean'] == 'yes':
        clean(path_calc,calc_info['N_blocks'])
   
    #get spinfree energies
    spinfree_en, spinfree_en_rescaled = get_spinfree_en(input_dict['method'], calc_info['N_roots'], calc_info['ndet'], calc_info['det_block_b'], input_dict['basename_b'],path_calc)

    #swap diplaced energies to maintain consistency when computing forces


    if input_dict['method']=='CASSCF':
        #swap idx: Q T S -> S T Q
        swap = rearrange_swap_idx_sf(swap_idx_sf, calc_info['N_roots'])
        spinfree_en = swap_array(spinfree_en, swap)
        spinfree_en_rescaled = swap_array(spinfree_en_rescaled, swap)
    elif input_dict['method']!='CASSCF':  
        #swap idx: Q T S -> S T Q
        swap = rearrange_swap_idx_sf(swap_idx_sf_det_NEV, calc_info['N_roots'])
        spinfree_en = swap_array(spinfree_en, swap)
        spinfree_en_rescaled = swap_array(spinfree_en_rescaled, swap)

    # Get H_soc
    if input_dict['method']=='CASSCF' or input_dict['method']=='QD-NEVPT2-diag':

        eig_val_b, eig_val_b_rescaled, _ , _ , eig_vec_b, H_soc =  get_H_soc(
                H_soc_dim,    
                calc_info,
                input_dict['basename_b'],
                path_calc,
                input_dict['b_mod'],
                input_dict['b_dir'],
                phase_b, #phase from WFoverlap matrix at CASSCF
                input_dict['method'],
                input_dict['socs_parsing'],
                spinfree_en,
                swap_idx,
                'yes') #print RME  
    

    if input_dict['method']=='QD-NEVPT2':

        eig_val_b, eig_val_b_rescaled, _ , _ , eig_vec_b, H_soc =  get_H_soc(
                H_soc_dim,    
                calc_info,
                input_dict['basename_b'],
                path_calc,
                input_dict['b_mod'],
                input_dict['b_dir'],
                phase_b_det_NEV, #phase from QD-NEVPT2 det-overlap matrix
                input_dict['method'],
                input_dict['socs_parsing'],
                spinfree_en,
                swap_idx_det_NEV, #swap_idx from det-overlap NEV  
                'yes') #print RME



    print_en(eig_val_b,'soc_en.txt',path_calc)
    print_en(spinfree_en,'spinfree_en.txt',path_calc)
    print_en(eig_val_b_rescaled,'soc_en_rescaled.txt',path_calc)
    print_en(spinfree_en_rescaled,'spinfree_en_rescaled.txt',path_calc)
    print_matrix(H_soc,'complex','H_soc',path_calc)

    if input_dict['nacs'] == 'yes':


        #As for equilibrium, nacs are computed for now at CASSCF level. Recompute CASSCF properties if method == 'QD-NEVPT2-diag'

         
        if input_dict['method'] == 'QD-NEVPT2-diag':

                # Extract determinant info
                calc_info = get_info_det_from_orca_output(
                        input_dict['basename_a'],
                        input_dict['basename_b'],
                        'CASSCF',
                        path_calc,
                        path_eq)
 
                 
                #get spinfree energies
                spinfree_en_CAS, _ = get_spinfree_en('CASSCF' , calc_info['N_roots'], calc_info['ndet'], calc_info['det_block_b'], input_dict['basename_b'],path_calc)
 
                eig_val_b_CAS , _ , _ , _ , eig_vec_b_CAS, _ =  get_H_soc(
                        H_soc_dim,    
                        calc_info,
                        input_dict['basename_b'],
                        path_calc,
                        input_dict['b_mod'],
                        input_dict['b_dir'],
                        phase_b,
                        'CASSCF',
                        input_dict['socs_parsing'],
                        spinfree_en_CAS,
                        swap_idx,
                        'no') #no print RME 

        else:

                eig_val_b_CAS = eig_val_b
                eig_vec_b_CAS = eig_vec_b



        #assign wfc for soc_der contribution
        if input_dict['method'] == 'CASSCF' or input_dict['method'] == 'QD-NEVPT2-diag':

            eig_vec_a_soc_der = eig_vec_a_CAS
            eig_vec_b_soc_der = eig_vec_b_CAS
            eig_val_b_soc_der = eig_val_b_CAS
            ov_spinfree_soc_der = ov_spinfree
             
        elif input_dict['method'] == 'QD-NEVPT2':

            eig_vec_a_soc_der = eig_vec_a
            eig_vec_b_soc_der = eig_vec_b
            eig_val_b_soc_der = eig_val_b
            ov_spinfree_soc_der = ov_spinfree_det_NEV



        # Phase correction on the displaced geometry at CAS level
        eig_vec_b_phase_corrected = phase_correction(
                eig_vec_a_soc_der, 
                eig_vec_b_soc_der, 
                eig_val_b_soc_der, 
                ov_spinfree_soc_der, 
                input_dict['ov_phase_correction'],
                input_dict['degeneracy_thresh'])
 

        # Compute U^T U
        get_SOC_overlap_matrix(eig_vec_a_soc_der,eig_vec_b_phase_corrected,input_dict['printlevel'] ,path_calc)

