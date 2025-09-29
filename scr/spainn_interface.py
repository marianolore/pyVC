# src/spainn_interface.py

from utils import *
import os
import numpy as np


def grad2spainn(en_grad):
    dim = en_grad.shape[1]
    dof = en_grad.shape[0]
    Nat = int(dof/3)
    xyz = 3

    
    forces = []
    for i in range(Nat):
        for j in range(dim):
            vec = []
            for k in range(xyz):
                vec.append(-1*en_grad[3*i + k, j, j]) #the -1 transform gradients into forces
            forces.append(vec)
    forces = np.array(forces)
    #transform forces in atomic units
    forces *= 2.41110877943989e-06

    #for debug, print forces in MOLCAS format
    print_forces_MOLCAS(forces,Nat,dim)

    return forces

def print_forces_MOLCAS(forces,Nat,n_states):
    forces = forces.reshape(Nat,n_states,3)
    forces_molcas = forces.transpose(1, 0, 2).flatten().real
    print_en(forces_molcas, 'forces_MOLCAS_format.dat','.')

    return None





def print_nacs_MOLCAS(nacs,roots,mult,representation):
    
    mult = mult[::-1]
    roots = roots[::-1]
    nacs_list=[]
    n_dof = len(nacs)
    offset=0
    for block in range(len(roots)):
       for idx_root1 in range(roots[block]):
           for idx_root2 in range(roots[block]):
               if idx_root2 > idx_root1:
                   for dof in range(n_dof):
                       nacs_list.append(nacs[dof, idx_root1 + offset, idx_root2 + offset])
       if representation == 'soc':
           offset += mult[block]*roots[block]
       elif representation == 'spinfree':
           offset += roots[block]
    nacs_to_print = abs(np.array(nacs_list).real)*(1/1.8897259886) #in Bohr
    print_en(nacs_to_print, 'nacs_MOLCAS_format.dat','.')


    return None

def nacs_soc2spinfree_representation(nacs,roots,mult):

    n_dof = len(nacs)
   
    #build the new nacs matrix 
    dim = 0
    for root in roots:
        dim += root

    new_nacs = np.zeros((n_dof,dim,dim), dtype = np.complex128)
    
    for dof in range(n_dof):

        offset1 = 0
        offset2 = 0
        for block in range(len(roots)):
           for idx1 in range(roots[block]):
               for idx2 in range(roots[block]):
                   new_nacs[dof, idx1 + offset1, idx2 + offset1] = nacs[dof, idx1 + offset2, idx2 + offset2]
           offset1 += roots[block]        
           offset2 += mult[block]*roots[block]

    return new_nacs

def nacs2spainn(nacs, calc_info, representation):

    #extract info
    n_dof = len(nacs)
    mult = calc_info['multiplicities']
    roots = calc_info['N_roots']

    #if nacs in spinfree representation, reduce dimention accordingly
    if representation == 'spinfree':
        nacs = nacs_soc2spinfree_representation(nacs,roots,mult)


    #initialise new nacs vector
    dim = len(nacs[0])
    nacs_sharc = np.zeros((n_dof , dim, dim), dtype = np.complex128)

    #each element of the nac vector is transformed in sharc Hamiltonian format with orca2sharc_matrix
    for dof in range(n_dof):
        nacs_sharc[dof] = orca2sharc_matrix(
                          nacs[dof],
                          mult,
                          roots,
                          representation)

    #For debugging, print nacs in MOLCAS format
    print_nacs_MOLCAS(nacs_sharc,roots,mult,representation)


       
    #now transfrom into format [N_atoms, N_couplings, R]
    #Important: here the upper triangle matrices are stored!

    Nat = int(n_dof/3)
    xyz = 3
    nacs_spainn = []
    for i in range(Nat):

        n_couplings = 0 #keep track and output the number of couplings

        for j1 in range(dim):
            for j2 in range(dim):      

                if j2>j1:  #store only the upper triangular part

                    n_couplings += 1
              
                    vec = []
              
                    for k in range(xyz):
              
                        vec.append(nacs_sharc[3*i + k, j1, j2]) 
              
                    nacs_spainn.append(vec)


    nacs_spainn = np.array(nacs_spainn)

    #transform nacs in atomic units: 1/ang to 1/bohr
    nacs_spainn *= 1/1.8897259886

    return nacs_spainn, n_couplings 





def remove_elements(matrix, element_indexes, placeholder):

    #Read matrix and elements to be removed and replace the string "placeholder" with removed values
    modified_matrix = matrix.astype(object)
    removed_values = []

    for row, col in element_indexes:
        removed_values.append(modified_matrix[row, col])
        modified_matrix[row, col] = placeholder  # Use to mark removed elements

    return modified_matrix, removed_values





def flatten_matrix(matrix,placeholder):
    #Flattens the matrix into a one-dimensional array excluding placeholder for removed elements.
    flattened = []
    for value in matrix.flatten():
        if value != placeholder:
            flattened.append(value)
    return np.array(flattened)






def flatten_matrix(matrix,placeholder):
    #Flattens the matrix into a one-dimensional array excluding placeholder for removed elements.
    flattened = []
    for value in matrix.flatten():
        if value != placeholder:
            flattened.append(value)
    return np.array(flattened)



def selection_rules_soc(M,R):
    #extract the ordering of the soc matrix indices in sharc format and apply soc selection rules
    #in output it gives the list of indeces that are zero by construction
    #the selection rules from Wigner-Ekart theorem are  Delta_S = +1,-1 Delta_ms = +1,-1
    #plus S1=S2 and ms1=ms2=0
    #plus S1=S2 and root1=root2
    

    indices = []
    # the reversed is needed to get indeces in sharc format. Without is for ORCA.
    for multiplicity, roots in zip(reversed(M), reversed(R)):
      S = int((multiplicity-1)/2)
      ms = -S
      for i in range(multiplicity):
          for root in range(roots):
              indices.append((multiplicity, ms, root))
          ms += 1    

    selection_rules = []
    for ind1, (multiplicity1, ms1, root1) in enumerate(indices):
      for ind2, (multiplicity2, ms2, root2) in enumerate(indices):
        S1 = int((multiplicity1-1)/2)
        S2 = int((multiplicity2-1)/2)
        #zero the up triangle part  
        if ind2 > ind1:
            selection_rules.append( [ind1, ind2] )
        else:
          #exclude singlet-singlet socs
          if (  S1 == S2
              and S1 == 0
              and S2 == 0):

              selection_rules.append( [ind1, ind2] )

          #exclude delta_S > 1
          if (abs(S1 - S2) > 1):
              selection_rules.append( [ind1, ind2] )

          #exclude delta_ms > 1
          if (abs(ms1 - ms2) > 1):
              selection_rules.append( [ind1, ind2] )

          #exclude diagonal terms

          if ind1 == ind2:
              selection_rules.append( [ind1, ind2] )

          #exclude S1=S2 and ms1=ms2=0.

          if S1 == S2 and ms1 == 0  and ms2 == 0 and ind1 != ind2 :
              selection_rules.append( [ind1, ind2] )
          
          #exclude S1=S2 and root1=root2.

          if multiplicity1 == multiplicity2 and root1 == root2:
              if [ind1, ind2] not in selection_rules:
                  selection_rules.append( [ind1, ind2] )     

    return selection_rules


def rebuild_matrix(array, original_size, real_imag, removed_indexes):

    #read the modified array and rebuild the matrix including zeros at removed_indeces position

    rebuilt_matrix = np.zeros((original_size, original_size), dtype=np.float128)
    current_index = 0

    for i in range(original_size):
        for j in range(original_size):
            if [i, j] in removed_indexes:
                rebuilt_matrix[i, j] = 0  # Insert zero for removed elements
            else:
                rebuilt_matrix[i, j] = array[current_index]
                current_index += 1
  
    
    #the removed indeces are referred to the lower triangular matrix. 
    #repopulate the upper triangular part according to real (symmetric) or imag (antisymmetric)
    
    for i in range(original_size):
        for j in range(original_size):
            if j>i:
                if real_imag == 'real':
                    rebuilt_matrix[i, j] = rebuilt_matrix[j, i]
                elif real_imag == 'imag':
                    rebuilt_matrix[i, j] = -1*rebuilt_matrix[j, i]


    return rebuilt_matrix


def orca2sharc_matrix(matrix, M, R, representation):

  matrix = np.array(matrix)


  #Transform in H_soc representation
  if representation == 'soc':

      #for each ms, the roots have to be reversed
      end = 0
      for block, (multiplicity, roots) in enumerate(zip(M, R)):
          for i in range(multiplicity):
                start = end  #block*multiplicity*roots + end + i*roots
                end   = start + roots
                indices = list(range(start, end))
                reversed_indices = indices[::-1]
                # Swap rows and columns based on the range
                matrix[indices, :] = matrix[reversed_indices, :]
                matrix[:, indices] = matrix[:, reversed_indices]
  

      #reverse the matrix:
      #matrix[::-1] is the matrix with all rows reversed.
      #for each row, row[::-1] reverse the columns
      new_matrix = [row[::-1] for row in matrix[::-1]]
      new_matrix = np.array(new_matrix)


  elif representation == 'spinfree':

      #for each ms, the roots have to be reversed
      end = 0
      for block, roots in enumerate(R):
                start = end  #block*roots + end + i*roots
                end   = start + roots
                indices = list(range(start, end))
                reversed_indices = indices[::-1]
                # Swap rows and columns based on the range
                matrix[indices, :] = matrix[reversed_indices, :]
                matrix[:, indices] = matrix[:, reversed_indices]
  

      #reverse the matrix:
      #matrix[::-1] is the matrix with all rows reversed.
      #for each row, row[::-1] reverse the columns
      new_matrix = [row[::-1] for row in matrix[::-1]]
      new_matrix = np.array(new_matrix)      
  
  return new_matrix


