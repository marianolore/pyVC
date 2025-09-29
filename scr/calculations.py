# src/calculations.py

from external_programs import *
from utils import *
import os
import warnings
import numpy as np
import copy
from scipy.optimize import linear_sum_assignment
from sympy.physics.quantum.cg import CG


def print_H_grad(soc_der, k_so, k_u, en_grad, eig_val_a, H_soc_dim, step, disp_dir, dof_dir, base_folder):
    
    n_dof = len(dof_dir)
    H_grad = np.zeros((n_dof, H_soc_dim, H_soc_dim), dtype=np.complex128)

    if soc_der == 'yes':
        H_grad = k_so + k_u

    else:
        H_grad = k_so

    for i in range(n_dof):
        for j in range(H_soc_dim):
            for k in range(H_soc_dim):
                H_grad[i,j,k] *= (eig_val_a[k] - eig_val_a[j])

    H_grad += en_grad

    out_real = os.path.join(base_folder,'grad_matrix_R.txt')
    out_imag = os.path.join(base_folder,'grad_matrix_C.txt')
    out_module = os.path.join(base_folder,'grad_matrix_module.txt')

    #Write real part
    with open(out_real,"w") as f:
        f.write(f'{n_dof}\n')
    for i in range(n_dof):
           with open(out_real,"a") as f:
            f.write(f'{i+1}\n')
            np.savetxt(f, H_grad[i].real, fmt="%.20f")
    #Write imaginary part
    with open(out_imag,"w") as f:
        f.write(f'{n_dof}\n')
    for i in range(n_dof):
           with open(out_imag,"a") as f:
            f.write(f'{i+1}\n')
            np.savetxt(f, H_grad[i].imag, fmt="%.20f")   
    #Write module
    with open(out_module,"w") as f:
        f.write(f'{n_dof}\n')
    for i in range(n_dof):
           with open(out_module,"a") as f:
            f.write(f'{i+1}\n')
            np.savetxt(f, np.abs(H_grad[i]), fmt="%.1f")    




def get_en_grad(dim, path_eq, disp_dir, dof_dir, base_folder, name, step, differentiation_type):
    eq_calc = 'no'
    pos_en = collect_energies_array(dim, disp_dir[0], dof_dir, name, base_folder, eq_calc)
    neg_en = collect_energies_array(dim, disp_dir[1], dof_dir, name, base_folder, eq_calc)

    n_dof = len(dof_dir)

    en_grad = np.zeros((n_dof, dim, dim), dtype=np.complex128)
    if differentiation_type == 'two-points':
      for i in range(n_dof):
        en_grad[i] = (pos_en[i] - neg_en[i]) / (2 * float(step))
    elif differentiation_type == 'polyfit':
        eq_calc = 'yes'
        eq_en = collect_energies_array(dim, path_eq, dof_dir, name, base_folder, eq_calc)

        for i in range(n_dof):
            for j in range(dim):
               x = np.array([-float(step), 0, float(step)])
               y = np.array([neg_en[i,j,j], eq_en[i,j,j], pos_en[i,j,j]])
               poly_coeff = np.polyfit(x, y, 2)
               en_grad[i,j,j] = poly_coeff[-2]
    return en_grad



def get_CI_vec(calc_info, basename, method, path_eq):

    out=open(os.path.join(path_eq,f'{basename}.out')).readlines()

    roots = calc_info['N_roots']
    multiplicities = calc_info['multiplicities']

    
    if method == 'CASSCF':

        #extract determinants CASSCF
        block=0
        dets=[]
        for line_idx, line in enumerate(out):
            if 'Spin-Determinant CI Printing' in line:
                det_block=[]
                line_offset=0
                end_block = 0
                while end_block==0:
                    current_line = out[line_idx+2+line_offset].split()
                    if len(current_line) == 2:
                         det_block.append(float(current_line[1]))
                    if len(current_line) == 1:
                        end_block=1
                    line_offset += 1        
                n_elements = int(len(det_block)/roots[block])      
                sublist=[]
                sublist = [det_block[i:i+n_elements] for i in range(0,len(det_block),n_elements)]
                dets.append(sublist)
                block+=1
    
    elif method == 'QD-NEVPT2':

        #extract determinants QD-NEVPT2
        block=0
        dets=[]
        check1=0
        check2=0
        check3=0
        for line_idx, line in enumerate(out):
            if 'QD-NEVPT2 Results' in line:
                check1=1
            if check1==1 and 'MULT ' in line:
                check2=1
            if check1==1 and check2==1 and 'ROOT ' in line:    
                det_block=[]
                line_offset=0
                end_block = 0
                while end_block==0:
                    current_line = out[line_idx+1+line_offset].split()
                    if len(current_line) == 2 and 'MULT' not in current_line:
                         det_block.append(float(current_line[1]))
                    if 'MULT' in current_line:
                        end_block=1
                    line_offset += 1        
                n_elements = int(len(det_block)/roots[block])      
                sublist=[]
                sublist = [det_block[i:i+n_elements] for i in range(0,len(det_block),n_elements)]
                dets.append(sublist)
                block+=1
                check2=0
                check3=0
            if block==len(roots):
                break
        
    return dets


def CI_overlap(CI_A, CI_B, roots, ov_thr, n_swap, allowed_bad_swap):

    ov_matrix = CI_A @ CI_B.T
    swap_idx_sf, phase, bad_diagonal_flag = swap_overlap_matrix_2(ov_matrix, roots, ov_thr, n_swap, allowed_bad_swap)

    return swap_idx_sf, phase, bad_diagonal_flag


def swap_overlap_matrix_2(ov_matrix, roots, ov_thr, n_swap, allowed_bad_swap):
    ov_matrix = np.array(ov_matrix)
    abs_ov_matrix = np.abs(ov_matrix)**2

    swap_idx_total = []
    start = 0
    bad_diag = 0

    for block_size in roots:
        
        if block_size == 0:
            continue  # Skip zero-sized blocks

        end = start + block_size

        # Extract the block
        block = abs_ov_matrix[start:end, start:end]
       
       
        # Solve the assignment problem for the block
        _, local_swap = linear_sum_assignment(-block)

        # Convert local swap to global indices
        global_swap = list(start + local_swap)
        swap_idx_total.extend(global_swap)

        start = end

    # Rearrange columns of the full matrix based on total swap index
    ov_matrix = ov_matrix[:, swap_idx_total]

    # Check the diagonal values
    diag_vals = np.diag(ov_matrix)
    abs_diag_vals = np.abs(np.diag(ov_matrix))**2    
  
    
#    if np.any(abs_diag_vals < ov_thr):
    if np.sum(abs_diag_vals < ov_thr) > allowed_bad_swap:
        bad_diagonal_flag = 1
    
    else:
        bad_diagonal_flag = 0

        # Fix the indices that failed the diagonal test but are still within the allowed limit
        bad_indices = np.where(abs_diag_vals < ov_thr)[0]
        if len(bad_indices) > 0:
            for idx in bad_indices:
                original_idx = idx
                current_idx = swap_idx_total.index(original_idx)
                # Swap it back to original position
                swap_idx_total[current_idx] = swap_idx_total[idx]
                swap_idx_total[idx] = original_idx

    #control size of root swap
    ref=np.arange(np.sum(roots))
    diff=ref-swap_idx_total

    #check how far were the swaps 
    for i in range(len(diff)):   
        if np.abs(diff[i])>n_swap: 
            bad_diagonal_flag=1

    
    # Extract signs
    phase = np.sign(diag_vals)

    return swap_idx_total, phase, bad_diagonal_flag


def swap_overlap_matrix(ov_matrix):

    ov_matrix = np.array(ov_matrix)
    abs_ov_matrix = abs(ov_matrix)

    # solve Hungarian algorithm for the absolute value of the ov matrix
    _ , swap_idx = linear_sum_assignment(-abs_ov_matrix)

    #rearrange ov_matrix
    ov_matrix = ov_matrix[:,swap_idx]

    bad_diag=0
    for diag in range(len(ov_matrix)):
        if np.abs(ov_matrix[diag,diag]) < 0.8:
            bad_diag=1

    return ov_matrix.tolist(), swap_idx, bad_diag



def get_det_overlap(calc_info, basenameA, basenameB, method, path_calc, path_eq, print_mat, remove_root):

    outA=open(os.path.join(path_eq,f'{basenameA}.out')).readlines()
    outB=open(os.path.join(path_calc,f'{basenameB}.out')).readlines()

    roots = calc_info['N_roots']
    multiplicities = calc_info['multiplicities']


    #extract determinants CASSCF
    block=0
    dets_A=[]
    for line_idx, line in enumerate(outA):
        if 'Spin-Determinant CI Printing' in line:
            det_block=[]
            line_offset=0
            end_block = 0
            while end_block==0:
                current_line = outA[line_idx+2+line_offset].split()
                if len(current_line) == 2:
                     det_block.append(float(current_line[1]))
                if len(current_line) == 1:
                    end_block=1
                line_offset += 1        
            n_elements = int(len(det_block)/roots[block])      
            sublist=[]
            sublist = [det_block[i:i+n_elements] for i in range(0,len(det_block),n_elements)]
            dets_A.append(sublist)
            block+=1
    

         
    block=0
    dets_B=[]
    for line_idx, line in enumerate(outB):
        if 'Spin-Determinant CI Printing' in line:
            det_block=[]
            line_offset=0
            end_block = 0
            while end_block==0:
                current_line = outB[line_idx+2+line_offset].split()
                if len(current_line) == 2:
                     det_block.append(float(current_line[1]))
                if len(current_line) == 1:
                    end_block=1
                line_offset += 1        
            n_elements = int(len(det_block)/roots[block])      
            sublist=[]
            sublist = [det_block[i:i+n_elements] for i in range(0,len(det_block),n_elements)]
            dets_B.append(sublist)
            block+=1



    #compute overlap
    ov_det=[]
    for block in range(len(roots)):
        A=np.matrix(dets_A[block])
        B=np.matrix(dets_B[block])
        ov_det.append(A@(B.T))

    dim_ov_matrix=0
    for root in roots:
        dim_ov_matrix+=root        
    ov_matrix=np.zeros((dim_ov_matrix,dim_ov_matrix))

    offset=0
    for block, n_roots in enumerate(roots):
        for row in range(len(ov_det[block])):
            for col in range(len(ov_det[block])):
                ov_matrix[row+offset,col+offset] = ov_det[block][row,col]
        offset+=n_roots        


    #adjust root flip
    if remove_root != 'None':
       ov_matrix = np.delete(ov_matrix, int(remove_root), axis = 0)
       ov_matrix = np.delete(ov_matrix, int(remove_root), axis = 1)
    ov_matrix, swap_idx_sf, bad_diag = swap_overlap_matrix(ov_matrix)
    ov_matrix = np.array(ov_matrix) 

    #phase correction
    phase_b_sf=[]
    for i in range(len(ov_matrix)):
        if (ov_matrix[i,i]/abs(ov_matrix[i,i]))!=1:
            phase_b_sf.append(-1.0)
            for j in range(len(ov_matrix)):
                ov_matrix[j,i]*=(-1)
        else:
            phase_b_sf.append(1.0)

    #correct phases according to swap_idx_sf
    phase_b_sf = swap_array(phase_b_sf, swap_idx_sf)

    if print_mat == 'yes':

        print_en(ov_matrix,'ovl_matrix_det_CAS.txt',path_calc)

       
    #print ovl_matrix_large:

    dim_ov_matrix_large=0
    for block, root in enumerate(roots):
        dim_ov_matrix_large+=root*multiplicities[block]        
    ov_matrix=np.zeros((dim_ov_matrix_large,dim_ov_matrix_large))
    offset=0
    for block, n_roots in enumerate(roots):
        for mult_idx in range(multiplicities[block]):  
            for row in range(len(ov_det[block])):
                for col in range(len(ov_det[block])):
                    ov_matrix[row+offset,col+offset] = ov_det[block][row,col]
            offset+=n_roots

    #adjust root flip
    ov_matrix, swap_idx, _ = swap_overlap_matrix(ov_matrix)
    ov_matrix = np.array(ov_matrix)

    

    #phase correction and save phase factors
    phase_b=[]
    for i in range(len(ov_matrix)):
        if (ov_matrix[i,i]/abs(ov_matrix[i,i]))!=1:
            phase_b.append(-1.0)
            for j in range(len(ov_matrix)):
                ov_matrix[j,i]*=(-1.0)
        else:
            phase_b.append(1.0)

    #correct phases according to swap_idx
    phase_b = swap_array(phase_b, swap_idx)
    if print_mat == 'yes':

        print_en(ov_matrix,'ovl_matrix_large_det_CAS.txt',path_calc)


    wfc_det_a = dets_A
    wfc_det_b = dets_B
    ov_spinfree_det = ov_matrix 

    if method != 'CASSCF':

        #extract determinants QD-NEVPT2
        block=0
        dets_A=[]
        check1=0
        check2=0
        check3=0
        for line_idx, line in enumerate(outA):
            if 'QD-NEVPT2 Results' in line:
                check1=1
            if check1==1 and 'MULT ' in line:
                check2=1
            if check1==1 and check2==1 and 'ROOT ' in line:    
                det_block=[]
                line_offset=0
                end_block = 0
                while end_block==0:
                    current_line = outA[line_idx+1+line_offset].split()
                    if len(current_line) == 2 and 'MULT' not in current_line:
                         det_block.append(float(current_line[1]))
                    if 'MULT' in current_line:
                        end_block=1
                    line_offset += 1        
                n_elements = int(len(det_block)/roots[block])      
                sublist=[]
                sublist = [det_block[i:i+n_elements] for i in range(0,len(det_block),n_elements)]
                dets_A.append(sublist)
                block+=1
                check2=0
                check3=0
            if block==len(roots):
                break
        
 
 
        block=0
        dets_B=[]
        check1=0
        check2=0
        check3=0
        for line_idx, line in enumerate(outB):
            if 'QD-NEVPT2 Results' in line:
                check1=1
            if check1==1 and 'MULT ' in line:
                check2=1
            if check1==1 and check2==1 and 'ROOT ' in line:    
                det_block=[]
                line_offset=0
                end_block = 0
                while end_block==0:
                    current_line = outB[line_idx+1+line_offset].split()
                    if len(current_line) == 2 and 'MULT' not in current_line:
                         det_block.append(float(current_line[1]))
                    if 'MULT' in current_line:
                        end_block=1
                    line_offset += 1        
                n_elements = int(len(det_block)/roots[block])      
                sublist=[]
                sublist = [det_block[i:i+n_elements] for i in range(0,len(det_block),n_elements)]
                dets_B.append(sublist)
                block+=1
                check2=0
                check3=0
            if block==len(roots):
                break
 
 
 
 
 
        #compute overlap
        ov_det=[]
        for block in range(len(roots)):
            A=np.matrix(dets_A[block])
            B=np.matrix(dets_B[block])
            ov_det.append(A@(B.T))
       
 
        #print ovl_matrix

        dim_ov_matrix=0
        for root in roots:
            dim_ov_matrix+=root        
        ov_matrix=np.zeros((dim_ov_matrix,dim_ov_matrix))
 
        offset=0
        for block, n_roots in enumerate(roots):
            for row in range(len(ov_det[block])):
                for col in range(len(ov_det[block])):
                    ov_matrix[row+offset,col+offset] = ov_det[block][row,col]
            offset+=n_roots        



        #adjust root flip
        if remove_root != 'None':
            ov_matrix = np.delete(ov_matrix, int(remove_root), axis = 0)
            ov_matrix = np.delete(ov_matrix, int(remove_root), axis = 1)
        ov_matrix, swap_idx_sf, bad_diag = swap_overlap_matrix(ov_matrix)
        ov_matrix = np.array(ov_matrix) 


        #phase correction
        phase_b_sf=[] 
        for i in range(len(ov_matrix)):
            if (ov_matrix[i,i]/abs(ov_matrix[i,i]))!=1:
                phase_b_sf.append(-1.0)
                for j in range(len(ov_matrix)):
                    ov_matrix[j,i]*=(-1)
            else:
                phase_b_sf.append(1.0)
            
        #correct phases according to swap_idx_sf
        phase_b_sf = swap_array(phase_b_sf, swap_idx_sf)

        if print_mat == 'yes':

            print_en(ov_matrix,'ovl_matrix_det_NEV.txt',path_calc)
 
           
        #print ovl_matrix_large

        dim_ov_matrix_large=0
        for block, root in enumerate(roots):
            dim_ov_matrix_large+=root*multiplicities[block]        
        ov_matrix=np.zeros((dim_ov_matrix_large,dim_ov_matrix_large))
        offset=0
        for block, n_roots in enumerate(roots):
            for mult_idx in range(multiplicities[block]):  
                for row in range(len(ov_det[block])):
                    for col in range(len(ov_det[block])):
                        ov_matrix[row+offset,col+offset] = ov_det[block][row,col]
                offset+=n_roots


        #adjust root flip
        ov_matrix, swap_idx, _ = swap_overlap_matrix(ov_matrix)
        ov_matrix = np.array(ov_matrix)
          

 
        #phase correction and save phase factors
        phase_b=[]
        for i in range(len(ov_matrix)):
            if (ov_matrix[i,i]/abs(ov_matrix[i,i]))!=1:
                phase_b.append(-1.0)
                for j in range(len(ov_matrix)):
                    ov_matrix[j,i]*=(-1.0)
            else:
                phase_b.append(1.0)



        #correct phases according to swap_idx
        phase_b = swap_array(phase_b, swap_idx)

        if print_mat == 'yes':

            print_en(ov_matrix,'ovl_matrix_large_det_NEV.txt',path_calc)


        wfc_det_a = dets_A
        wfc_det_b = dets_B
        ov_spinfree_det = ov_matrix

    return phase_b, phase_b_sf, ov_spinfree_det, swap_idx, swap_idx_sf, wfc_det_a, wfc_det_b, bad_diag


def differentiate_array(array_positive, array_negative, step, differentiation_type):

    n_dof = (array_positive.shape)[0]
    H_soc_dim = (array_positive.shape)[1]

    diff_array = np.zeros((n_dof, H_soc_dim, H_soc_dim), dtype=array_positive.dtype)
    if differentiation_type == 'two-points':
      for i in range(n_dof):
         diff_array[i] = (array_positive[i] - array_negative[i]) / (2 * float(step))

    elif differentiation_type == 'polyfit':
      array_equilibrium = np.zeros((n_dof, H_soc_dim, H_soc_dim), dtype=array_positive.dtype) 
      array_negative = zero_diag_of_array(array_negative)
      array_positive = zero_diag_of_array(array_positive)
      for i in range(n_dof):
          for j in range(H_soc_dim):
              for k in range(H_soc_dim):
                  x = np.array([-float(step), 0, float(step)])
                  y = np.array([
                    array_negative[i, j, k],
                    array_equilibrium[i, j, k],
                    array_positive[i, j, k]
                    ])
                  poly_coeff = np.polyfit(x, y, 2)
                  diff_array[i, j, k] = poly_coeff[-2]
      


    diff_array = zero_diag_of_array(diff_array)
    return diff_array

def spinfree2soc_array(array,soc_vec):

    n_dof = (array.shape)[0]
    H_soc_dim = (array.shape)[1]

    rot_array = np.zeros((n_dof, H_soc_dim, H_soc_dim), dtype=array.dtype)

    for i in range(n_dof):
        rot_array[i] = np.matmul(np.matmul(np.conjugate(soc_vec.T),array[i]),soc_vec)

    return rot_array


def soc2spinfree_array(array,soc_vec):

    n_dof = (array.shape)[0]
    H_soc_dim = (array.shape)[1]

    rot_array = np.zeros((n_dof, H_soc_dim, H_soc_dim), dtype=array.dtype)

    for i in range(n_dof):
        rot_array[i] = np.matmul(np.matmul(soc_vec, array[i]), np.conjugate(soc_vec.T))

    return rot_array




def CAS2PT2_nacs(basename, path_eq, calc_info, nacs_spinfree):
    
    #open equilibrium output
    out=open(f'{os.path.join(path_eq,basename)}.out').readlines()

    #get calc info
    N_roots = calc_info['N_roots']
    multiplicities = calc_info['multiplicities']
    n_dof = len(nacs_spinfree)
    size_reduced_nacs = 0
    for roots in N_roots:
        size_reduced_nacs += roots

    #initialise reduced_nacs_spinfree array
    reduced_nacs_spinfree = np.zeros((n_dof, size_reduced_nacs, size_reduced_nacs))

    #extract nacs not expanded in multiplicities (i.e. from ovl_matrix.txt)
    for dof in range(n_dof):
          counter_reduced = 0
          counter_full = 0
          for mult_idx, mult in enumerate(multiplicities):
              for root_row in range(N_roots[mult_idx]):
                  for root_col in range(N_roots[mult_idx]):
                      reduced_nacs_spinfree[dof][root_row + counter_reduced,root_col + counter_reduced] = (
                              nacs_spinfree[dof][root_row + counter_full,root_col + counter_full])
              counter_reduced += N_roots[mult_idx]
              counter_full += N_roots[mult_idx]*mult 







def swap_array(array, swap_idx):

    array = np.array(array)
    array = array[swap_idx]

    return array

def rearrange_swap_idx_sf(swap_idx, roots): #S,T,Q -> Q,T,S

    dim=0
    for root in roots:
        dim+=root

    #split index array according to roots block
    tmp_vec=[]
    idx=0
    for root in roots:
        tmp_vec.append(swap_idx[idx:idx+root])
        idx+=root

    #reverse the index array
    reversed_swap = tmp_vec[::-1]

    #remornalize all the blocks
    swap_new = [(block-min(block)) for block in reversed_swap]

    #add back the root index (reversed)
    offset = 0
    for root_idx, root in enumerate(reversed(roots)):
        swap_new[root_idx] += offset
        offset += root

    #combine blocks
    swap_new = np.concatenate(swap_new)
 
    return swap_new





def extract_overlap_matrix(N_blocks,N_roots,multiplicities,wf_ortho, printlevel, path_calc):
    

    ovl_matrix = []
    for i in range(N_blocks):
        b = []
        string = 'block_'+str(i+1)
        filename = os.path.join(path_calc,string,'WFo.out')
        wf_out = open(filename).readlines()

        for line_n, line in enumerate(wf_out):
            if (
                    wf_ortho == 'overlap'
                    and 'Overlap matrix <PsiA_i|PsiB_j>' in line
                    ):
                ov_line = line_n
                break
            elif (
                    wf_ortho == 'renormalized'
                    and 'Renormalized overlap matrix <PsiA_i|PsiB_j>' in line
                    ):
                ov_line = line_n
                break
            elif (
                    wf_ortho == 'ortho'
                    and 'Orthonormalized overlap matrix <PsiA_i|PsiB_j>' in line
                    ):
                ov_line = line_n
                break

        for j in range(N_roots[i]):
            a=[]
            for k in range(N_roots[i]):
                a.append(float(wf_out[ov_line+2+j].split()[2+k])) 
            b.append(a)
        ovl_matrix.append(b)  
    

    ov = [] # spin-free overlap matrix n_roots*n_roots
    ov_large = [] # expanded overlap matrix over multiplicities (n_roots*mult)x(n_roots*mult)
       
    for i in range(N_blocks):
      for l in range(multiplicities[i]):  
        prev_entries = 0
        next_entries = 0
        for j in range(i):
            prev_entries += N_roots[j]*multiplicities[j]
        prev_entries += l*N_roots[i]
        for j in range(i+1,N_blocks):
            next_entries += N_roots[j]*multiplicities[j]
        next_entries += N_roots[i]*(multiplicities[i]-l-1)  
        for k in range(N_roots[i]):
            h = []
            for j in range(prev_entries):
                h.append(0.0)
            for j in range(N_roots[i]):
                h.append(ovl_matrix[i][k][j])
            for j in range(next_entries):
                h.append(0.0)
            ov_large.append(h)




    for i in range(N_blocks):
        prev_blocks = i
        for j in range(N_roots[i]):
         h = []
         for p in range(prev_blocks):
            for q in range(N_roots[p]):
             h.append(0.0)
         for k in range(N_roots[i]):
            h.append(float(ovl_matrix[i][j][k]))
         for p in range(i+1,N_blocks):
            for q in range(N_roots[p]):
              h.append(0.0) 
         ov.append(h)


    #Very important step: adjust root flip
    ov, swap_idx_sf, _ = swap_overlap_matrix(ov)
    ov_large, swap_idx, _ = swap_overlap_matrix(ov_large)
    # Phase correction here 
    phase_b = []
    for i in range(len(ov)):
             if (float(ov[i][i])/abs(float(ov[i][i])))!= 1:
                 for j in range(len(ov)):
                     ov[j][i] = float(ov[j][i])*(-1) 

    for i in range(len(ov_large)):
             if (float(ov_large[i][i])/abs(float(ov_large[i][i])))!= 1:
                 phase_b.append(float(-1)) #phase: PHASE.dat
                 for j in range(len(ov_large)):
                     ov_large[j][i] = float(ov_large[j][i])*(-1)
             else:
                 phase_b.append(1.0)   
    
    #correct phases according to swap_idx
    phase_b = swap_array(phase_b, swap_idx)

                
   
    string = ''
    for i in range(len(ov)):
        for j in range(len(ov)):
            string += '%s ' % (ov[i][j])
        string+='\n'    
    overlap_matrix_file=os.path.join(path_calc,'ovl_matrix.txt')
    writefile(overlap_matrix_file,string)


   
    if printlevel == '1':
        large_matrix_elements_counter = 0
        for i in range(len(ov)):
            for j in range(len(ov)):
                if ov[i][i] > 0.98:
                    large_matrix_elements_counter += 1
        if large_matrix_elements_counter < len(ov):            
                print(f'In {path_calc}:')
                print(f'Warning: the number of large overlap matrix elements (> 0.98) is smaller then the matrix dimension.')
        for i in range(len(ov)):
            if ov[i][i] < 0.98:
                print(f'In {path_calc}:')
                print(f'Warning: spinfree eigenstate {i} has overlap significantly smaller than 1: {ov[i][i]}.')


    string=''
    for i in range(len(ov_large)):
        for j in range(len(ov_large)):
            string+='%s ' % (ov_large[i][j])
        string+='\n'
    overlap_matrix_file=os.path.join(path_calc,'ovl_matrix_large.txt')
    writefile(overlap_matrix_file,string)


    return phase_b, ov_large, swap_idx, swap_idx_sf

def Hungarian_algorithm(eig_vec_a,eig_vec_b):

    #compute overlap matrix module
    M = np.abs(np.matmul(eig_vec_a.getH(),eig_vec_b))

    # Solve assignment problem (Hungarian algorithm)
    row_ind, col_ind = linear_sum_assignment(-M) # Maximizing requires negating M
    
    # reorder the eigenvectors of b
    eig_vec_b = eig_vec_b[:, col_ind]

    return eig_vec_b, col_ind


def phase_correction(eig_vec_a,eig_vec_b,eig_val_b,ov_spinfree,correction,degeneracy_thresh):


    #first: use Hungarian algorithm to reorder eig_vec_b and eig_val_b according to large overlap with equilibrium
    eig_vec_b, perm = Hungarian_algorithm(eig_vec_a,eig_vec_b)
    eig_val_b = eig_val_b[perm]


    if correction == 'yes':
        M = np.matmul(np.matmul(eig_vec_a.getH(),ov_spinfree),eig_vec_b)
    else:    
        M = np.matmul(eig_vec_a.getH(),eig_vec_b)


    # Critical step to determine degeneracies and treat complex phases
    for i in range(len(eig_val_b)):
        for j in range(len(eig_val_b)):
            if (eig_val_b[i]-eig_val_b[j]) < float(degeneracy_thresh) and (eig_val_b[i]-eig_val_b[j]) > -1*float(degeneracy_thresh):
                continue
            else:
                M[i,j] = 0 + 1j*0

    u,s,vh = np.linalg.svd(M,full_matrices=False)
    P = np.matmul(u,vh)
    eig_vec_b_phase_corrected = np.matmul(eig_vec_b,P.getH())

    return eig_vec_b_phase_corrected



def get_SOC_overlap_matrix(eig_vec_a,eig_vec_b,printlevel,path_calc):

    ov_SOC_real_file=os.path.join(path_calc,'ov_matrix_SOCR.txt')
    ov_SOC_im_file=os.path.join(path_calc,'ov_matrix_SOCI.txt')

    SOC_ov  =  np.matmul(eig_vec_a.getH(),eig_vec_b)
 

    if printlevel == '1':
      for i in range(len(eig_vec_a)):
        if SOC_ov[i,i].real < 0.8:
            print(f'Warning: SOC eigenstate {i} has overlap significantly smaller than 1: {SOC_ov[i,i]}. Adjust degeneracy_thresh.')

    np.savetxt(ov_SOC_real_file, SOC_ov.real, fmt='%.18e')
    np.savetxt(ov_SOC_im_file, SOC_ov.imag, fmt='%.18e')


def RMES2H_ORCA(rmes, rmes_idx, energies , mult, roots):


    index_1 = []
    index_2 = []
    soc_val = []
    au2cm = 2.1947463136314e+5

    for element_idx, RME in zip(rmes_idx[0] , rmes[0]):
        
        #get quantum numbers
        S1 = float(element_idx[0])
        M1 = int(2*S1+1)
        block1 = mult.index(M1)
        root1 = element_idx[2]


        S2 = float(element_idx[1])
        M2 = int(2*S2+1)
        block2 = mult.index(M2)
        root2 = element_idx[3]

        if abs(S1-S2) < 2:
            if S1==S2 and root1==root2:
                idx1, idx2, val = build_soc(block1, block2 , M1, M2, S1, S2, root1, root2, RME)
                index_1.extend(idx1)
                index_2.extend(idx2)
                soc_val.extend(val)
                if M1==M2:
                    idx1, idx2, val = build_soc(block1, block2 , M1, M2, S1, S2, root2, root1, -RME)
                    index_1.extend(idx1)
                    index_2.extend(idx2)
                    soc_val.extend(val)
            else:
                entry_idx = [S1, S2, root1, root2]
                entry_val = [RME[0], RME[1], RME[2]]
                idx1, idx2, val = build_soc(block1, block2 , M1, M2, S1, S2, root1, root2, RME)
                index_1.extend(idx1)
                index_2.extend(idx2)
                soc_val.extend(val)
                if M1==M2:
                    idx1, idx2, val = build_soc(block1, block2 , M1, M2, S1, S2, root2, root1, -RME)
                    index_1.extend(idx1)
                    index_2.extend(idx2)
                    soc_val.extend(val)


    #expand energies over roots
    dim_spinfree = len(energies[0])
    reversed_spinfree_en = list(energies[0][::-1]) #reverse order
    count = 0
    tmp_vec = []
    for block in range(len(roots)):
        tmp_block=[]
        for root in range(roots[block]): #NB: roots is already in the correct QTS format
            tmp_block.append(reversed_spinfree_en[root+count])
        count += roots[block]
        tmp_block.reverse() #reverse each multiplicity block
        for j in range(mult[block]): #expand over Ms
            tmp_vec.append(tmp_block)

    #concatenate elements of tmp_vec
    diag_H_soc = np.array(sum(tmp_vec, []))

    #build diagonal H_soc
    dim = len(diag_H_soc)
    H_SOC = np.matrix(np.zeros((dim, dim), dtype = np.complex128))
    H_SOC += np.diag(diag_H_soc)*au2cm

    #get H_soc indexes
    indexes_HSOC=[]
    for block, m in enumerate(mult):
        S = float((m-1)/2) #multiplicity to spin
        for m_idx in range(m):
            ms = S - m_idx #loop over ms from S to -S
            for state in range(roots[block]):
                indexes_HSOC.append([block, ms, state])

    #build off-diagonal H_soc    
    for i_idx, i in enumerate(indexes_HSOC):
        for j_idx, j in enumerate(indexes_HSOC):
            for soc_idx1, soc_1 in enumerate(index_1):
                if soc_1 == i:
                    if  index_2[soc_idx1] == j:
                        H_SOC[i_idx,j_idx] = soc_val[soc_idx1].real + 1j*soc_val[soc_idx1].imag
                        H_SOC[j_idx,i_idx] = soc_val[soc_idx1].real - 1j*soc_val[soc_idx1].imag

                


    return H_SOC        



def build_soc(block1, block2, M1, M2, S1,S2,root1,root2,RME):

    index_1 =[]
    index_2 =[]
    soc_val = []

    if M1==M2:
        L0 = 0+1j*RME[2]/2
        LP = RME[1]/2/np.sqrt(2) + 1j*RME[0]/2/np.sqrt(2)
        for idx1 in range(M1):
            ms1 = S1-idx1
            for idx2 in range(M2):
                ms2 = S2-idx2
                if ms1 == ms2:
                    fac = float(CG(S2,ms2,1,0,S1,ms1).doit())*(np.sqrt(S1*(S1+1))/S1)
                    soc_element = fac*L0
                    index_1.append([block1, ms1, root1])
                    index_2.append([block2, ms2, root2])
                    soc_val.append(soc_element)

                elif  ms2 == ms1-1 :
                    fac = -float(CG(S2,ms2,1,1,S1,ms1).doit())*(np.sqrt(S1*(S1+1))/S1)
                    soc_element = fac*LP
                    index_1.append([block1, ms1, root1])
                    index_2.append([block2, ms2, root2])
                    soc_val.append(soc_element)

    
    elif M1!=M2:
        L0 = 0+1j*RME[2]
        LM = RME[1]/np.sqrt(2) -1j*RME[0]/np.sqrt(2)
        LP = RME[1]/np.sqrt(2) +1j*RME[0]/np.sqrt(2)
        for idx1 in range(M1):
            ms1 = S1-idx1
            for idx2 in range(M2):
                ms2 = S2-idx2
                if ms1 == ms2:
                    fac = -float(CG(S2,ms2,1,0,S1,ms1).doit())/np.sqrt(2)
                    soc_element = fac*L0
                    index_1.append([block1, ms1, root1])
                    index_2.append([block2, ms2, root2])
                    soc_val.append(soc_element)

                elif ms1 == ms2-1:
                    fac = float(CG(S2,ms2,1,-1,S1,ms1).doit())/np.sqrt(2)
                    soc_element = fac*LM
                    index_1.append([block1, ms1, root1])
                    index_2.append([block2, ms2, root2])
                    soc_val.append(soc_element)

                elif ms1 == ms2+1:
                    fac = float(CG(S2,ms2,1,1,S1,ms1).doit())/np.sqrt(2)
                    soc_element = fac*LP
                    index_1.append([block1, ms1, root1])
                    index_2.append([block2, ms2, root2])
                    soc_val.append(soc_element)
                    

    return index_1, index_2, soc_val                



def buildRMES_matrix(rmes , rmes_idx , mult , roots):

    dim = 0
    for idx in range(len(roots)):
        dim += roots[idx]

    idx_rmes_mat = []

    LxS = np.zeros((dim,dim))
    LyS = np.zeros((dim,dim))
    LzS = np.zeros((dim,dim))
   

    for element, element_idx in zip(rmes[0], rmes_idx[0]):

        #in rmes_idx blocks are identified with the spin
        mult1 = int(2*element_idx[0]+1)
        block1 = int( mult.index(mult1) )
        root1 = int(element_idx[2])

        mult2 = int(2*element_idx[1]+1)
        block2 = int( mult.index(mult2) )
        root2 = int(element_idx[3])

        offset1 = 0
        offset2 = 0
        for i in range(block1):
            offset1 += roots[i]

        for i in range(block2):
            offset2 += roots[i]

        idx1 = offset1 + root1
        idx2 = offset2 + root2

        idx_rmes_mat.append([idx1,idx2])

        RME=np.zeros(3)
        RME[0] = element[0]
        RME[1] = element[1]
        RME[2] = element[2]

        LxS[idx1,idx2] =  RME[0]
        LxS[idx2,idx1] =  -RME[0]

        LyS[idx1,idx2] =  RME[1]
        LyS[idx2,idx1] =  -RME[1]

        LzS[idx1,idx2] =  RME[2]
        LzS[idx2,idx1] =  -RME[2]


    return LxS, LyS, LzS, np.array(idx_rmes_mat)


def remove_root_vec(calc_info, input_dict):

    """
    correct the root_info vector according to remove root
    """

    roots = calc_info['N_roots']
    
    if input_dict['remove_root'] != 'None':

        #correct roots info
        #expand in asending indexes: [[0,1,2,3],[4,5,6],...]
        roots_idx = [val.tolist()
                     for val in
                     np.split(np.arange(np.cumsum(calc_info['N_roots'])[-1]),np.cumsum(calc_info['N_roots'])[:-1])]


        #identify root block and pop the last value
        for idx,i in enumerate(roots_idx):
            if int(input_dict['remove_root']) in i:
                roots_idx[idx].pop(len(i)-1)
         
        roots = []
        for i in roots_idx:
            roots.append(len(i))
    
        
    return roots



def remove_root_en(energies, calc_info, input_dict):

    if input_dict['remove_root'] != 'None':

        roots = calc_info['N_roots']
 
        #transform energies: S,T,Q -> Q,T,S
        energies[0] = np.concatenate(np.split(energies[0],np.cumsum(roots)[:-1])[::-1])
 
        #remove root (Q,T,S)
        energies = np.delete(energies, int(input_dict['remove_root']), axis = 1)
 
        #correct roots info according to remove root
        roots = remove_root_vec(calc_info, input_dict)
 
        #transform energies: Q,T,S -> S,T,Q with the removed value
        energies[0] = np.concatenate(np.split(energies[0],np.cumsum(roots)[:-1])[::-1])

    return energies

def CI2array(ci_vec):

    #get info dim
    CI_dim = 0
    n_states = 0 
    for block in range(len(ci_vec)):
        CI_dim += len(ci_vec[block][0])
        n_states += len(ci_vec[block])

    #prepare ci array
    ci_array = np.zeros((n_states,CI_dim))

    #fill ci array
    bias_row=0
    bias_col=0
    for block in range(len(ci_vec)):
        for row in range(len(ci_vec[block])):
            for col in range(len(ci_vec[block][0])):
                ci_array[row+bias_row, col+bias_col] = ci_vec[block][row][col]
        bias_row+=len(ci_vec[block])        
        bias_col+=len(ci_vec[block][0])        
        
 
    return ci_array


def remove_root_CI(ci_vec,calc_info, input_dict):

    """
    correct the CI vector according to remove root
    """

    roots = calc_info['N_roots']
    vec = copy.deepcopy(ci_vec) #create a deepcopy to avoid overwriting
    if input_dict['remove_root'] != 'None':

        #correct roots info
        #expand in asending indexes: [[0,1,2,3],[4,5,6],...]
        roots_idx = [val.tolist()
                     for val in
                     np.split(np.arange(np.cumsum(calc_info['N_roots'])[-1]),np.cumsum(calc_info['N_roots'])[:-1])]


        #identify root block and pop the last value from ci vector
        for idx,i in enumerate(roots_idx):
            if int(input_dict['remove_root']) in i:
                vec[idx].pop(len(i)-1)
         
    
    return vec


def reorder_CI(ci_vec, swap_idx_sf, phase):

    # Reorder states
    ci_vec = ci_vec[swap_idx_sf, :]

    #phase correction
    ci_vec *= np.array(phase)[:, np.newaxis]

    return ci_vec

def reorder_energies(energies, swap_idx_sf, roots):

    #transform energies: S,T,Q -> Q,T,S. NB: here roots enter in reversed order
    energies[0] = np.concatenate(np.split(energies[0],np.cumsum(roots[::-1])[:-1])[::-1])

    #swap roots
    energies[0] = energies[0][swap_idx_sf]

    #transform energies: Q,T,S -> S,T,Q with swapped roots
    energies[0] = np.concatenate(np.split(energies[0],np.cumsum(roots)[:-1])[::-1])

    return energies




def remove_root_RMES(rmes, rmes_idx, calc_info, input_dict):
  
    if input_dict['remove_root'] != 'None':

        remove_root = input_dict['remove_root']
 
        #build RMES matrix: LxS, LyS, LzS
        LxS, LyS, LzS, idx_rmes_mat = buildRMES_matrix(rmes, 
                                              rmes_idx, 
                                              calc_info['multiplicities'], 
                                              calc_info['N_roots'])
 
 
 
        #remove root RMES matrix
        LxS = np.delete(LxS, int(remove_root), axis = 0)
        LxS = np.delete(LxS, int(remove_root), axis = 1)
        LyS = np.delete(LyS, int(remove_root), axis = 0)
        LyS = np.delete(LyS, int(remove_root), axis = 1)
        LzS = np.delete(LzS, int(remove_root), axis = 0)
        LzS = np.delete(LzS, int(remove_root), axis = 1)
      
 
        #rebuild RMES vectors
  
        #first remove indexes that contain remove_root
        tmp = idx_rmes_mat
        tmp_full_idx = rmes_idx
        offset = 0 #each delete the index has to be shifted
        for idx,i in enumerate(idx_rmes_mat):
            if int(remove_root) in i:
                tmp = np.delete(tmp, idx-offset, axis = 0)
                tmp_full_idx = np.delete(tmp_full_idx, idx-offset, axis = 1)
                offset+=1
 
        #rescale all indexes > remove_root
        tmp2 = tmp
        for idx, i in enumerate(tmp):
            if tmp[idx,0] > int(remove_root):
                tmp2[idx,0] -= 1
            if tmp[idx,1] > int(remove_root):  
                tmp2[idx,1] -= 1
 
        rmes_idx = tmp_full_idx
        idx_rmes_mat = tmp2     
        rmes = np.zeros((1,len(idx_rmes_mat),3))
 
 
        # fill the new rmes vectors
        for idx, i in enumerate(idx_rmes_mat):
                rmes[0,idx,0] = LxS[i[0],i[1]]
                rmes[0,idx,1] = LyS[i[0],i[1]]
                rmes[0,idx,2] = LzS[i[0],i[1]]



    return rmes, rmes_idx


def reorder_RMES(rmes, rmes_idx, swap_idx_sf, phase , roots, mult):
   

    #build RMES matrix: LxS, LyS, LzS
    LxS, LyS, LzS, idx_rmes_mat = buildRMES_matrix(rmes, 
                                          rmes_idx, 
                                          mult, 
                                          roots)



    #reorder states
    idx = np.ix_(swap_idx_sf, swap_idx_sf)
    LxS = LxS[idx]
    LyS = LyS[idx]
    LzS = LzS[idx]

    

    #correct phase
    phase_matrix = np.outer(phase, phase)
    LxS *= phase_matrix
    LyS *= phase_matrix
    LzS *= phase_matrix



    #rebuild RMES vectors
    for idx, i in enumerate(idx_rmes_mat):
            rmes[0,idx,0] = LxS[i[0],i[1]]
            rmes[0,idx,1] = LyS[i[0],i[1]]
            rmes[0,idx,2] = LzS[i[0],i[1]]



    return rmes, rmes_idx

def reorder_RMES_old(rmes, rmes_idx, swap_idx_sf, phase ,calc_info, input_dict):
   
    #This function should be written better...

    remove_root = input_dict['remove_root']

    #build RMES matrix: LxS, LyS, LzS
    LxS, LyS, LzS, idx_rmes_mat = buildRMES_matrix(rmes, 
                                          rmes_idx, 
                                          calc_info['multiplicities'], 
                                          calc_info['N_roots'])



    #swap RMES matrix
    if remove_root != 'None':    
      LxS = np.delete(LxS, int(remove_root), axis = 0)
      LxS = np.delete(LxS, int(remove_root), axis = 1)
      LyS = np.delete(LyS, int(remove_root), axis = 0)
      LyS = np.delete(LyS, int(remove_root), axis = 1)
      LzS = np.delete(LzS, int(remove_root), axis = 0)
      LzS = np.delete(LzS, int(remove_root), axis = 1)
  

    LxS = LxS[:,swap_idx_sf]
    LxS = LxS[swap_idx_sf,:]

    LyS = LyS[:,swap_idx_sf]
    LyS = LyS[swap_idx_sf,:]

    LzS = LzS[:,swap_idx_sf]
    LzS = LzS[swap_idx_sf,:]
    

    #correct phase if required
    if input_dict['global_phase_tracking'] == 'yes':

        for i in range(len(phase)):
            for j in range(len(phase)):

                LxS[i,j] = LxS[i,j]*phase[i]*phase[j]
                LyS[i,j] = LyS[i,j]*phase[i]*phase[j]
                LzS[i,j] = LzS[i,j]*phase[i]*phase[j]

    #rebuild RMES vectors
 
    if remove_root != 'None':

        #first remove indexes that contain remove_root
        tmp = idx_rmes_mat
        tmp_full_idx = rmes_idx
        offset = 0 #each delete the index has to be shifted
        for idx,i in enumerate(idx_rmes_mat):
            if int(remove_root) in i:
                tmp = np.delete(tmp, idx-offset, axis = 0)
                tmp_full_idx = np.delete(tmp_full_idx, idx-offset, axis = 1)
                offset+=1

        #rescale all indexes > remove_root
        tmp2 = tmp
        for idx, i in enumerate(tmp):
            if tmp[idx,0] > int(remove_root):
                tmp2[idx,0] -= 1
            if tmp[idx,1] > int(remove_root):  
                tmp2[idx,1] -= 1

        rmes_idx = tmp_full_idx
        idx_rmes_mat = tmp2     
        rmes = np.zeros((1,len(idx_rmes_mat),3))


    # fill the new rmes vectors
    for idx, i in enumerate(idx_rmes_mat):
            rmes[0,idx,0] = LxS[i[0],i[1]]
            rmes[0,idx,1] = LyS[i[0],i[1]]
            rmes[0,idx,2] = LzS[i[0],i[1]]



    return rmes, rmes_idx


def reorder_all(root_flag, energies, ci_vec, rmes, rmes_idx, swap_idx_sf, phase, bad_diagonal_flag, roots, mult):


    if bad_diagonal_flag == 0:

        energies = reorder_energies(energies, swap_idx_sf, roots)
        rmes, rmes_idx = reorder_RMES(rmes, rmes_idx, swap_idx_sf, phase , roots, mult)
        ci_vec = reorder_CI(ci_vec, swap_idx_sf, phase)
        root_flag = 1

    elif bad_diagonal_flag == 1:

        root_flag = 0

    return root_flag, energies, ci_vec, rmes, rmes_idx    



def RME2Hsoc(RME_list , mult, roots, path_calc, print_RME):

    #list RME to print
    print_RME_val=[]
    print_RME_idx=[]

    index_1 = []
    index_2 = []
    soc_val = []


    for element in RME_list:


        #get quantum numbers
        block1 = int(element.split()[0])
        M1 = mult[block1]
        S1 = (M1-1)/2
        root1 = int(element.split()[4])

        block2 = int(element.split()[2])
        M2 = mult[block2]
        S2 = (M2-1)/2
        root2 = int(element.split()[5])

        #get RME
        RME=np.zeros(3)
        RME[0] = float(element.split()[6])
        RME[1] = float(element.split()[7])
        RME[2] = float(element.split()[8])


        if abs(S1-S2) < 2:
            if S1==S2 and root1==root2:
                idx1, idx2, val = build_soc(block1, block2 , M1, M2, S1, S2, root1, root2, RME)
                index_1.extend(idx1)
                index_2.extend(idx2)
                soc_val.extend(val)
                if M1==M2: 
                    idx1, idx2, val = build_soc(block1, block2 , M1, M2, S1, S2, root2, root1, -RME)
                    index_1.extend(idx1)
                    index_2.extend(idx2)
                    soc_val.extend(val)
            else:
                entry_idx = [S1, S2, root1, root2]
                entry_val = [RME[0], RME[1], RME[2]]
                print_RME_idx.append(entry_idx)
                print_RME_val.append(entry_val)
                idx1, idx2, val = build_soc(block1, block2 , M1, M2, S1, S2, root1, root2, RME)
                index_1.extend(idx1)
                index_2.extend(idx2)
                soc_val.extend(val)
                if M1==M2:
                    idx1, idx2, val = build_soc(block1, block2 , M1, M2, S1, S2, root2, root1, -RME)
                    index_1.extend(idx1)
                    index_2.extend(idx2)
                    soc_val.extend(val)

    if print_RME == 'yes':

        print_matrix(np.matrix(print_RME_idx), 'real', 'RME_idx', path_calc)
        print_matrix(np.matrix(print_RME_val), 'real', 'RME', path_calc)

    return index_1, index_2, soc_val



def get_H_soc(dim, calc_info, basename, path_calc, b_mod, b_dir, phase, method, socs_parsing, spinfree_en, swap_idx, print_RME):
    
    out=open(f'{os.path.join(path_calc,basename)}.out').readlines()


    # Get matrices from ORCA output
    H_SOC = np.matrix(np.zeros((dim, dim), dtype = np.complex128))
    Lx = np.matrix(np.zeros((dim, dim), dtype = np.complex128))
    Ly = np.matrix(np.zeros((dim, dim), dtype = np.complex128))
    Lz = np.matrix(np.zeros((dim, dim), dtype = np.complex128))
    Sx = np.matrix(np.zeros((dim, dim), dtype = np.complex128))
    Sy = np.matrix(np.zeros((dim, dim), dtype = np.complex128))
    Sz = np.matrix(np.zeros((dim, dim), dtype = np.complex128))    

    #prepare matrix of indices
    ind_matrix = np.empty((dim, dim), dtype=object) #initialise an empty index matrix

    roots = calc_info['N_roots']
    mult = calc_info['multiplicities']

    #generate list of indices
    indexes_HSOC=[]

        
    for block, m in enumerate(mult):    
        S = float((m-1)/2) #multiplicity to spin
        for m_idx in range(m):
            ms = S - m_idx #loop over ms from S to -S
#            ms = -S + m_idx #loop over ms from -S to S
            for state in range(roots[block]):
                indexes_HSOC.append([block, ms, state])

    #fill ind_matrix with lists of indices
    for i in range(dim):
        for j in range(dim):
            ind_matrix[i,j] = [indexes_HSOC[i], indexes_HSOC[j]]



    N_rows = dim//6
    rest = dim-N_rows*6

    #Warning: ORCA6 doesn't print spin matreces unless printlevel = 4. In this case of printlevel < 4, S_i L_i are always set to zero.
    if method == 'CASSCF':
      SOC_type = 'QDPT WITH CASSCF DIAGONAL ENERGIES'
    elif method ==  'QD-NEVPT2-diag':
#      Warning: For now QD-NEVPT2-diag uses SOC matrix elements at CAS level. Not fully consistent
      SOC_type = 'QDPT WITH NEVPT2 DIAGONAL ENERGIES'
    elif method == 'QD-NEVPT2':
      SOC_type = 'QDPT WITH QD-NEVPT2 ENERGIES AND CI-VECTORS'  

    H_SOC_label = '<Block Root  S    Ms  | HSOC |  Block Root  S    Ms>'
    SOC = 0
    spin_matrix = [0,0,0,0,0,0] #count for Lx Ly Lz Sx Sy Sz

    #detect spin-spin coupling
    for iline,line in enumerate(out):

        if 'Calculating Spin-Spin Coupling Integrals' in line:

            H_SOC_label = '<Block Root  S    Ms  | HSOC + HSSC |  Block Root  S    Ms>'

            if socs_parsing != '1':

                socs_parsing = '1' #switch to socs_parsing 1 if spin-spin coupling detected

            break

   
    for iline,line in enumerate(out):

     if SOC_type in line:

         SOC = 1

     if (
             ('Real part:' in line) 
             and (SOC == 1)
             and (socs_parsing == '0')):
      
      for i in range(dim):

                for j in range(N_rows):

                    for k in range(6):

                          H_SOC[i,k+j*6] = float(out[iline+2+i+(dim+1)*j].replace("-", " -").split()[k+1])
                for k in range(rest):

                    H_SOC[i,k+(dim-rest)] = float(out[iline+2+i+(N_rows)*(dim+1)].replace("-", " -").split()[k+1])

     if (
             ('Image part:' in line) 
             and (SOC==1)
             and (socs_parsing == '0')):

      for i in range(dim):

                for j in range(N_rows):

                    for k in range(6):

                          H_SOC[i,k+j*6] = H_SOC[i,k+j*6].real + 1j*float(out[iline+2+i+(dim+1)*j].replace("-", " -").split()[k+1])

                for k in range(rest):

                    H_SOC[i,k+(dim-rest)] = H_SOC[i,k+(dim-rest)].real + 1j* float(out[iline+2+i+(N_rows)*(dim+1)].replace("-", " -").split()[k+1])
      
      SOC = 0

     if ( 
          (H_SOC_label in line) 
          and (SOC == 1) 
          and (socs_parsing == '1')):

          #extract socs values
          count = 2
          space = 4 #spaces between index1 and index2

          while True:

              line_idx = iline + count

              if len(out[line_idx].split()) < 10: #exit at the end of SOCs elements list
                  break

              #get indexes
              index1 = []


              index1.append(float(out[line_idx].split()[0])) #block
              index1.append(float(float(out[line_idx].split()[3]))) #Ms
              index1.append(float(out[line_idx].split()[1])) #root


              index2 = []

              index2.append(float(out[line_idx].split()[0+space])) #block
              index2.append(float(float(out[line_idx].split()[3+space]))) #Ms
              index2.append(float(out[line_idx].split()[1+space])) #root

              #get socs value: real and imag
              soc_element_real = float(out[line_idx].split()[8])
              soc_element_imag = float(out[line_idx].split()[9])

              for i_idx, i in enumerate(indexes_HSOC):
                  for j_idx, j in enumerate(indexes_HSOC):
                      if i == index1 and j == index2:
                          #values are stored in cm-1
                          H_SOC[i_idx,j_idx] = (soc_element_real.real + 1j*soc_element_imag)
                          H_SOC[j_idx,i_idx] = (soc_element_real.real - 1j*soc_element_imag)
               

              
              count += 1       

          SOC=0
          


     if ( 
          ('CALCULATED REDUCED SOC MATRIX ELEMENTS' in line) 
          and (SOC == 1) 
          and (socs_parsing == '2')):
          
          #extract socs values
          count = 5
          space = 4 #spaces between index1 and index2
          RME_list=[] #reduced matrix elements (RME)

          while True:

              line_idx = iline + count

              if len(out[line_idx].split()) < 9: #exit at the end of SOCs elements list
                  break

              #get lines of RME
              RME_list.append(out[line_idx].replace("(", "").replace(")", "")) #block
                          
              
              count += 1       

          SOC=0
          #build Hamiltonian
          index_1, index_2, soc_val = RME2Hsoc(RME_list , mult , roots, path_calc, print_RME)
          for i_idx, i in enumerate(indexes_HSOC):
              for j_idx, j in enumerate(indexes_HSOC):
                  for soc_idx1, soc_1 in enumerate(index_1):
                      if soc_1 == i:
                          if  index_2[soc_idx1] == j:
                              #values are stored in cm-1
                              H_SOC[i_idx,j_idx] = soc_val[soc_idx1].real + 1j*soc_val[soc_idx1].imag
                              H_SOC[j_idx,i_idx] = soc_val[soc_idx1].real - 1j*soc_val[soc_idx1].imag

     if 'LX MATRIX IN CI BASIS' in line:

      spin_matrix[0] += 1

      if (
                 (spin_matrix[0] == 1 and method == 'CASSCF')
              or (spin_matrix[0] == 2 and method == 'QD-NEVPT2-diag')
              or (spin_matrix[0] == 3 and method == 'QD-NEVPT2')):

        for i in range(dim):

                 for j in range(N_rows):

                     for k in range(6):

                           Lx[i,k+j*6] = 0 + 1j*float(out[iline+5+i+(dim+1)*j].replace("-", " -").split()[k+1])

                 for k in range(rest):

                     Lx[i,k+(dim-rest)] = 0 + 1j*float(out[iline+5+i+(N_rows)*(dim+1)].replace("-", " -").split()[k+1])

     if 'LY MATRIX IN CI BASIS' in line:

      spin_matrix[1] += 1

      if (
                 (spin_matrix[1] == 1 and method == 'CASSCF')
              or (spin_matrix[1] == 2 and method == 'QD-NEVPT2-diag')
              or (spin_matrix[1] == 3 and method == 'QD-NEVPT2')):         

        for i in range(dim):

                for j in range(N_rows):

                    for k in range(6):

                          Ly[i,k+j*6] = 0 + 1j*float(out[iline+5+i+(dim+1)*j].replace("-", " -").split()[k+1])

                for k in range(rest):

                    Ly[i,k+(dim-rest)] = 0 + 1j*float(out[iline+5+i+(N_rows)*(dim+1)].replace("-", " -").split()[k+1])

     if 'LZ MATRIX IN CI BASIS' in line:

      spin_matrix[2] += 1

      if (
                 (spin_matrix[2] == 1 and method == 'CASSCF')
              or (spin_matrix[2] == 2 and method == 'QD-NEVPT2-diag')
              or (spin_matrix[2] == 3 and method == 'QD-NEVPT2')):         

        for i in range(dim):

                for j in range(N_rows):

                    for k in range(6):

                          Lz[i,k+j*6] = 0 + 1j*float(out[iline+5+i+(dim+1)*j].replace("-", " -").split()[k+1])

                for k in range(rest):

                    Lz[i,k+(dim-rest)] = 0 + 1j*float(out[iline+5+i+(N_rows)*(dim+1)].replace("-", " -").split()[k+1])

     if 'SX MATRIX IN CI BASIS' in line:

      spin_matrix[3] += 1

      if (
                 (spin_matrix[3] == 1 and method == 'CASSCF')
              or (spin_matrix[3] == 2 and method == 'QD-NEVPT2-diag')
              or (spin_matrix[3] == 3 and method == 'QD-NEVPT2')):         

        for i in range(dim):

                 for j in range(N_rows):

                     for k in range(6):

                           Sx[i,k+j*6] = float(out[iline+5+i+(dim+1)*j].replace("-", " -").split()[k+1])*0.5
                 for k in range(rest):

                     Sx[i,k+(dim-rest)] = float(out[iline+5+i+(N_rows)*(dim+1)].replace("-", " -").split()[k+1])*0.5

     if 'SY MATRIX IN CI BASIS' in line:

      spin_matrix[4] += 1

      if (
                 (spin_matrix[4] == 1 and method == 'CASSCF')
              or (spin_matrix[4] == 2 and method == 'QD-NEVPT2-diag')
              or (spin_matrix[4] == 3 and method == 'QD-NEVPT2')):         

        for i in range(dim):

                for j in range(N_rows):

                    for k in range(6):

                          Sy[i,k+j*6] =  0 + 1j*float(out[iline+5+i+(dim+1)*j].replace("-", " -").split()[k+1])*0.5

                for k in range(rest):

                    Sy[i,k+(dim-rest)] = 0 + 1j*float(out[iline+5+i+(N_rows)*(dim+1)].replace("-", " -").split()[k+1])*0.5
     
     if 'SZ MATRIX IN CI BASIS' in line:

      spin_matrix[5] += 1

      if (
                 (spin_matrix[5] == 1 and method == 'CASSCF')
              or (spin_matrix[5] == 2 and method == 'QD-NEVPT2-diag')
              or (spin_matrix[5] == 3 and method == 'QD-NEVPT2')):         

        for i in range(dim):

                for j in range(N_rows):

                    for k in range(6):

                          Sz[i,k+j*6] = float(out[iline+5+i+(dim+1)*j].replace("-", " -").split()[k+1])*0.5

                for k in range(rest):

                    Sz[i,k+(dim-rest)] = float(out[iline+5+i+(N_rows)*(dim+1)].replace("-", " -").split()[k+1])*0.5



    #Swap H_soc off-diagonal, L matreces. NB: phase vector and energies have already been swapped before
    if len(swap_idx) != 0 :

        H_SOC = H_SOC[:,swap_idx]
        H_SOC = H_SOC[swap_idx,:]

        Lx = Lx[:,swap_idx]
        Lx = Lx[swap_idx,:]

        Ly = Ly[:,swap_idx]
        Ly = Ly[swap_idx,:]

        Lz = Lz[:,swap_idx]
        Lz = Lz[swap_idx,:]


    #Phase correction
    for i in range(dim):
        for j in range(dim):
           H_SOC[i,j] = H_SOC[i,j]*phase[i]*phase[j]
           Lx[i,j] = Lx[i,j]*phase[i]*phase[j]
           Ly[i,j] = Ly[i,j]*phase[i]*phase[j]
           Lz[i,j] = Lz[i,j]*phase[i]*phase[j]




    #the input diagonal energies are added to H_SOC. 

    #expand spinfree_en: input (S,T,Q); output (Q,T,S) 
    roots = calc_info['N_roots']
    mult = calc_info['multiplicities']
    dim_spinfree = len(spinfree_en)
    
    reversed_spinfree_en = list(spinfree_en[::-1]) #reverse order
    count = 0
    tmp_vec = []
    for block in range(len(roots)):
        tmp_block=[]
        for root in range(roots[block]): #NB: roots is already in the correct QTS format
            tmp_block.append(reversed_spinfree_en[root+count])
        count += roots[block]
        tmp_block.reverse() #reverse each multiplicity block
        for j in range(mult[block]): #expand over Ms
            tmp_vec.append(tmp_block)

    #concatenate elements of tmp_vec
    spinfree_en = np.array(sum(tmp_vec, []))

    #add spinfree energies to H_SOC
    if socs_parsing == '1' or socs_parsing == '2':

        for i in range(dim):
            H_SOC[i,i] = spinfree_en[i] + 1j*0
    
    elif socs_parsing == '0':

        for i in range(dim):
            H_SOC[i,i] = (spinfree_en[i]/2.1947463136314e+5) + 1j*0


    
    if socs_parsing == '0':
       
        # Build H_soc with Zeeman 
        conv_factor = 2.12719107865677e-6 
        gs = 2.002319304362
 
        B = float(b_mod)
        B_vec = [float(val) for val in b_dir.split()]


        H_SOC_B = H_SOC + conv_factor*B*((gs*Sx+Lx)*B_vec[0]+(gs*Sy+Ly)*B_vec[1]+(gs*Sz+Lz)*B_vec[2])


 
        # Diagonalise H_soc
        eig_val,eig_vec = np.linalg.eigh(H_SOC_B)

        #transform in cm-1
        H_SOC_B *= 2.1947463136314e+5
        

        eig_val_rescaled = (eig_val-eig_val[0])*2.1947463136314e+5
        eig_val *= 2.1947463136314e+5
 
        spinfree_en_rescaled = (spinfree_en-spinfree_en[0])*2.1947463136314e+5
        spinfree_en *= 2.1947463136314e+5

    elif socs_parsing == '1' or socs_parsing == '2':

        au2cm = 2.1947463136314e+5
        conv_factor = 2.12719107865677e-6 * au2cm
        gs = 2.002319304362

        B = float(b_mod)
        B_vec = [float(val) for val in b_dir.split()]


        H_SOC_B = H_SOC + conv_factor*B*((gs*Sx+Lx)*B_vec[0]+(gs*Sy+Ly)*B_vec[1]+(gs*Sz+Lz)*B_vec[2])
        # Normalise matrix

        scaling_factor = np.max(np.abs(H_SOC_B)) #get larger matrix element

        normalized_H_SOC_B = H_SOC_B / scaling_factor

        # Diagonalise normalized H_soc
        eig_val_normalized ,eig_vec = np.linalg.eigh(normalized_H_SOC_B)
       
        eig_val = eig_val_normalized * scaling_factor


      
        eig_val_rescaled = (eig_val-eig_val[0])
        spinfree_en_rescaled = (spinfree_en-spinfree_en[0])

    return eig_val, eig_val_rescaled, spinfree_en, spinfree_en_rescaled, eig_vec, H_SOC_B
