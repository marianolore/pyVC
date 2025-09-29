# src/train_nn.py

from utils import *
import numpy as np
import torch
import torchmetrics
import pytorch_lightning as pl
import schnetpack as spk
import spainn
import spainn.properties as sp
from ase.db import connect

def train_nn(input_dict):

    #connect to database
    db = connect(input_dict['database'])

    #set torch precition
    torch.set_float32_matmul_precision(input_dict['torch_precision'])

    #set number of atomwise features
    n_atom_basis = int(input_dict['n_atom_basis'])

    #set cosine cutoff in Angstrom
    cutoff = float(input_dict['cutoff'])

    #set number of interaction layers
    n_interactions = int(input_dict['n_interactions'])
    n_layers = int(input_dict['n_layers'])
    if input_dict['n_hidden'] == 'None':
        n_hidden = None
    else:
        n_hidden = int(input_dict['n_hidden'])

    #set basis representation
    basis_rep = input_dict['basis_rep']

    #set number of basis
    rbf_size = int(input_dict['rbf_size'])

    #set batch size
    batch = int(input_dict['batch_size'])

    #set percentage of energy in loss function
    en_loss_weight = float(input_dict['en_loss_weight'])

    #set representation
    representation = input_dict['representation']

    #set percentage of training and validation points
    train_split = float(input_dict['train_split'])
    val_split = float(input_dict['val_split'])

    #set number of epochs
    epochs = int(input_dict['epochs'])

    #set offset
    if input_dict['offset'] == 'yes':
        offset = True
    elif input_dict['offset'] == 'no':
        offset = False

    #remove atomref
    if input_dict['remove_atom_ref'] == 'yes':
        atom_ref = True
    elif input_dict['remove_atom_ref'] == 'no':
        atom_ref = False


    #train energies 

    if input_dict['properties'] == 'en':


        if input_dict['inference'] == 'only':

            inference_en(
                    input_dict['database'], 
                    input_dict['en_train_dir'], 
                    cutoff)

        else:


            train_en(
                    input_dict['database'],
                    input_dict['en_train_dir'],
                    representation,
                    n_atom_basis, 
                    cutoff, 
                    n_interactions,
                    n_layers,
                    n_hidden,
                    basis_rep, 
                    rbf_size, 
                    batch, 
                    train_split, 
                    val_split, 
                    epochs, 
                    offset, 
                    atom_ref)


            if input_dict['inference'] == 'yes':

                inference_en(
                        input_dict['database'],
                        input_dict['en_train_dir'],
                        cutoff)

    #train energies and forces

    elif input_dict['properties'] == 'en_forc':

        if input_dict['inference'] == 'only':

            inference_en_forc(
                    input_dict['database'], 
                    input_dict['en_forces_train_dir'], 
                    cutoff)

        else:

            train_en_forc(
                input_dict['database'],
                input_dict['en_forces_train_dir'],
                representation,
                n_atom_basis, 
                cutoff, 
                n_interactions,
                n_layers,
                n_hidden,
                basis_rep, 
                rbf_size, 
                batch, 
                train_split, 
                val_split, 
                epochs, 
                offset, 
                atom_ref,
                en_loss_weight)

            if input_dict['inference'] == 'yes':

                inference_en_forc(
                        input_dict['database'],
                        input_dict['en_forces_train_dir'],
                        cutoff)



    #train energies and socs

    elif input_dict['properties'] == 'en_socs':

        if input_dict['inference'] == 'only':

            inference_en_socs(
                    input_dict['database'], 
                    input_dict['en_socs_train_dir'], 
                    cutoff)

        else:

            train_en_socs(
                input_dict['database'],
                input_dict['en_socs_train_dir'],
                representation,
                n_atom_basis, 
                cutoff, 
                n_interactions,
                n_layers,
                n_hidden,
                basis_rep, 
                rbf_size, 
                batch, 
                train_split, 
                val_split, 
                epochs, 
                offset, 
                atom_ref,
                en_loss_weight)

            if input_dict['inference'] == 'yes':

                inference_en_socs(
                        input_dict['database'],
                        input_dict['en_socs_train_dir'],
                        cutoff)



    #train energies forces and socs

    elif input_dict['properties'] == 'en_forc_socs':

        if input_dict['inference'] == 'only':

            inference_en_forc_socs(
                    input_dict['database'], 
                    input_dict['en_forces_socs_train_dir'], 
                    cutoff)

        else:

            train_en_forc_socs(
                input_dict['database'],
                input_dict['en_forces_socs_train_dir'],
                representation,
                n_atom_basis, 
                cutoff, 
                n_interactions,
                n_layers,
                n_hidden,
                basis_rep, 
                rbf_size, 
                batch, 
                train_split, 
                val_split, 
                epochs, 
                offset, 
                atom_ref,
                en_loss_weight)

            if input_dict['inference'] == 'yes':

                inference_en_forc_socs(
                        input_dict['database'],
                        input_dict['en_forces_socs_train_dir'],
                        cutoff)



    #train socs
        
    elif input_dict['properties'] == 'socs':

        if input_dict['inference'] == 'only':

            inference_socs(
                    input_dict['database'], 
                    input_dict['socs_train_dir'], 
                    cutoff)

        else:

            train_socs(
                    input_dict['database'],
                    input_dict['socs_train_dir'],
                    representation,
                    n_atom_basis, 
                    cutoff, 
                    n_interactions,
                    n_layers,
                    n_hidden,
                    basis_rep, 
                    rbf_size, 
                    batch, 
                    train_split, 
                    val_split, 
                    epochs) 


            if input_dict['inference'] == 'yes':

                inference_socs(
                        input_dict['database'],
                        input_dict['socs_train_dir'],
                        cutoff)



    #train rmes
        
    elif input_dict['properties'] == 'rmes':

        if input_dict['inference'] == 'only':

            inference_rmes(
                    input_dict['database'], 
                    input_dict['rmes_train_dir'], 
                    cutoff)

        else:

            train_rmes(
                    input_dict['database'],
                    input_dict['rmes_train_dir'],
                    representation,
                    n_atom_basis, 
                    cutoff, 
                    n_interactions,
                    n_layers,
                    n_hidden,
                    basis_rep, 
                    rbf_size, 
                    batch, 
                    train_split, 
                    val_split, 
                    epochs) 


            if input_dict['inference'] == 'yes':

                inference_rmes(
                        input_dict['database'],
                        input_dict['rmes_train_dir'],
                        cutoff)



    #train nacs
        
    elif input_dict['properties'] == 'nacs':

        if input_dict['inference'] == 'only':

            inference_nacs(
                    input_dict['database'], 
                    input_dict['nacs_train_dir'], 
                    cutoff)

        else:

            train_nacs(
                    input_dict['database'],
                    input_dict['nacs_train_dir'],
                    representation,
                    n_atom_basis, 
                    cutoff, 
                    n_interactions,
                    n_layers,
                    n_hidden,
                    basis_rep, 
                    rbf_size, 
                    batch, 
                    train_split, 
                    val_split, 
                    epochs) 


            if input_dict['inference'] == 'yes':

                inference_nacs(
                        input_dict['database'],
                        input_dict['nacs_train_dir'],
                        cutoff)

    return None    




def train_en_forc(database, model_dir, representation, n_atom_basis, cutoff, n_interactions, n_layers, n_hidden, basis_rep, rbf_size, batch, train_split, val_split, epochs, offset, atom_ref, en_loss_weight):

    #connect to database
    db = connect(database)

    #extract number of states
    n_states = len(db[1].data['energy'][0])

    #create model directory
    os.makedirs(model_dir, exist_ok=True)


    #prepare data
    data_module = spainn.SPAINN(
            n_states = n_states, 
            n_nacs = 0,
            n_rmes = 0,
            datapath = database, 
            batch_size = batch, 
            num_train = train_split, 
            num_val = val_split, 
            split_file = os.path.join(model_dir, 'split.npz'),
            splitting=spk.data.splitting.RandomSplit(),
            load_properties=['energy', 'forces'],
            transforms=[
                spk.transform.RemoveOffsets(spainn.SPAINN.energy, remove_mean = offset, remove_atomrefs = atom_ref),
                spk.transform.ASENeighborList(cutoff = cutoff),
                spk.transform.CastTo32(),
                ],
            )

    # setup
    data_module.prepare_data()
    data_module.setup()

    #calculates pairwise distances between atoms
    pairwise_distance = spk.atomistic.PairwiseDistances()

    # SchNet Representation
    if basis_rep == 'gaussian':
        radial_basis = spk.nn.GaussianRBF(n_rbf = rbf_size, cutoff = cutoff)
    elif basis_rep == 'bessel':
        radial_basis = spk.nn.BesselRBF(n_rbf = rbf_size, cutoff = cutoff)

    if representation == 'schnet':    

           rep = spk.representation.SchNet(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )

    elif representation == 'painn':

           rep = spk.representation.PaiNN(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )           

    # output models
    pred_energy = spainn.Atomwise(
            n_in = n_atom_basis,
            n_out = n_states,
            output_key = spainn.SPAINN.energy,
            n_layers = n_layers,
            n_hidden = n_hidden
            ) 

    pred_forces = spainn.Forces(
            energy_key=spainn.SPAINN.energy,
            force_key=spainn.SPAINN.forces
            )

    #NN potential

    nnpot = spk.model.NeuralNetworkPotential(
            representation = rep,
            input_modules = [pairwise_distance],
            output_modules = [pred_energy, pred_forces],
            input_dtype_str='float32',
            do_postprocessing=True,
            postprocessors=[
                spk.transform.CastTo64(),
                spk.transform.AddOffsets(spainn.SPAINN.energy, add_mean = offset, add_atomrefs = atom_ref),
                ]
            )


    #loss function 

    output_energy = spk.task.ModelOutput(
            name = spainn.SPAINN.energy,
            loss_fn = torch.nn.MSELoss(),
            loss_weight = en_loss_weight,
            metrics={
                "MAE": torchmetrics.MeanAbsoluteError(),
                }
            )
        
    output_forces = spk.task.ModelOutput(
            name = spainn.SPAINN.forces,
            loss_fn = torch.nn.MSELoss(),
            loss_weight = (1 - en_loss_weight),
            metrics={
                "MAE": torchmetrics.MeanAbsoluteError(),
                }
            )

    #task

    task = spk.task.AtomisticTask(
            model = nnpot,
            outputs = [output_energy, output_forces],
            optimizer_cls = torch.optim.AdamW,
            optimizer_args = {"lr": 1e-4},
            scheduler_monitor = "val_loss"
            )

    #callback: to be checked

    callbacks = [
            spk.train.ModelCheckpoint(
                model_path = os.path.join(model_dir, "best_model_E_F"),
                save_last = True,
                save_top_k = 1,
                monitor = "val_loss"
                )
            ]

    #trainer

    import warnings; warnings.simplefilter('ignore')
    trainer = pl.Trainer(
            log_every_n_steps = 1,
            callbacks = callbacks,
            logger = pl.loggers.TensorBoardLogger(save_dir = model_dir),
            default_root_dir = model_dir,
            max_epochs = epochs
            )

    trainer.fit(task, datamodule=data_module)

    return None


def train_en_socs(database, model_dir, representation, n_atom_basis, cutoff, n_interactions, n_layers, n_hidden, basis_rep, rbf_size, batch, train_split, val_split, epochs, offset, atom_ref, en_loss_weight):

    #connect to database
    db = connect(database)

    #extract number of states
    n_states = len(db[1].data['energy'][0])
    n_states_socs = len(db[1].data['socs'][0])

    #create model directory
    os.makedirs(model_dir, exist_ok=True)


    #prepare data
    data_module = spainn.SPAINN(
            n_states = n_states, 
            n_nacs = 0,
            n_rmes = 0,
            datapath = database, 
            batch_size = batch, 
            num_train = train_split, 
            num_val = val_split, 
            split_file = os.path.join(model_dir, 'split.npz'),
            splitting=spk.data.splitting.RandomSplit(),
            load_properties=['energy', 'socs'],
            transforms=[
                spk.transform.RemoveOffsets(spainn.SPAINN.energy, remove_mean = offset, remove_atomrefs = atom_ref),
                spk.transform.ASENeighborList(cutoff = cutoff),
                spk.transform.CastTo32(),
                ],
            )

    # setup
    data_module.prepare_data()
    data_module.setup()

    #calculates pairwise distances between atoms
    pairwise_distance = spk.atomistic.PairwiseDistances()

    # SchNet Representation
    if basis_rep == 'gaussian':
        radial_basis = spk.nn.GaussianRBF(n_rbf = rbf_size, cutoff = cutoff)
    elif basis_rep == 'bessel':
        radial_basis = spk.nn.BesselRBF(n_rbf = rbf_size, cutoff = cutoff)

    if representation == 'schnet':    

           rep = spk.representation.SchNet(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )

    elif representation == 'painn':

           rep = spk.representation.PaiNN(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )           

    # output models
    pred_energy = spainn.Atomwise(
            n_in = n_atom_basis,
            n_out = n_states,
            output_key = spainn.SPAINN.energy,
            n_layers = n_layers,
            n_hidden = n_hidden
            ) 


    pred_socs = spainn.model.Socs(
            n_in = n_atom_basis,
            n_out = n_states_socs,
            socs_key = 'socs',
            n_layers = n_layers,
            n_hidden = n_hidden
            )    

    #NN potential

    nnpot = spk.model.NeuralNetworkPotential(
            representation = rep,
            input_modules = [pairwise_distance],
            output_modules = [pred_energy, pred_socs],
            input_dtype_str='float32',
            do_postprocessing=True,
            postprocessors=[
                spk.transform.CastTo64(),
                spk.transform.AddOffsets(spainn.SPAINN.energy, add_mean = offset, add_atomrefs = atom_ref),
                ]
            )


    #loss function 

    output_energy = spk.task.ModelOutput(
            name = spainn.SPAINN.energy,
            loss_fn = torch.nn.MSELoss(),
            loss_weight = 0.1,
            metrics={
                "MAE": torchmetrics.MeanAbsoluteError(),
                }
            )
        

    output_socs = spk.task.ModelOutput(
            name = 'socs',
            loss_fn = spainn.loss.PhaseLossComplex(),
            loss_weight = 0.9,
            metrics={
                 "MAE": spainn.metric.PhaseMAE(),
#                "MAE": torchmetrics.MeanAbsoluteError(),
                }
            )



    #task

    task = spk.task.AtomisticTask(
            model = nnpot,
            outputs = [output_energy, output_socs],
            optimizer_cls = torch.optim.AdamW,
            optimizer_args = {"lr": 1e-4},
            scheduler_monitor = "val_loss"
            )

    #callback: to be checked

    callbacks = [
            spk.train.ModelCheckpoint(
                model_path = os.path.join(model_dir, "best_model_E_S"),
                save_last = True,
                save_top_k = 1,
                monitor = "val_loss"
                )
            ]

    #trainer

    import warnings; warnings.simplefilter('ignore')
    trainer = pl.Trainer(
            log_every_n_steps = 1,
            callbacks = callbacks,
            logger = pl.loggers.TensorBoardLogger(save_dir = model_dir),
            default_root_dir = model_dir,
            max_epochs = epochs
            )

    trainer.fit(task, datamodule=data_module)

    return None


def train_en_forc_socs(database, model_dir, representation, n_atom_basis, cutoff, n_interactions, n_layers, n_hidden, basis_rep, rbf_size, batch, train_split, val_split, epochs, offset, atom_ref, en_loss_weight):

    #connect to database
    db = connect(database)

    #extract number of states
    n_states = len(db[1].data['energy'][0])
    n_states_socs = len(db[1].data['socs'][0])

    #create model directory
    os.makedirs(model_dir, exist_ok=True)


    #prepare data
    data_module = spainn.SPAINN(
            n_states = n_states, 
            n_nacs = 0,
            n_rmes = 0,
            datapath = database, 
            batch_size = batch, 
            num_train = train_split, 
            num_val = val_split, 
            split_file = os.path.join(model_dir, 'split.npz'),
            splitting=spk.data.splitting.RandomSplit(),
            load_properties=['energy', 'forces', 'socs'],
            transforms=[
                spk.transform.RemoveOffsets(spainn.SPAINN.energy, remove_mean = offset, remove_atomrefs = atom_ref),
                spk.transform.ASENeighborList(cutoff = cutoff),
                spk.transform.CastTo32(),
                ],
            )

    # setup
    data_module.prepare_data()
    data_module.setup()

    #calculates pairwise distances between atoms
    pairwise_distance = spk.atomistic.PairwiseDistances()

    # SchNet Representation
    if basis_rep == 'gaussian':
        radial_basis = spk.nn.GaussianRBF(n_rbf = rbf_size, cutoff = cutoff)
    elif basis_rep == 'bessel':
        radial_basis = spk.nn.BesselRBF(n_rbf = rbf_size, cutoff = cutoff)

    if representation == 'schnet':    

           rep = spk.representation.SchNet(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )

    elif representation == 'painn':

           rep = spk.representation.PaiNN(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )           

    # output models
    pred_energy = spainn.Atomwise(
            n_in = n_atom_basis,
            n_out = n_states,
            output_key = spainn.SPAINN.energy,
            n_layers = n_layers,
            n_hidden = n_hidden
            ) 

    pred_forces = spainn.Forces(
            energy_key=spainn.SPAINN.energy,
            force_key=spainn.SPAINN.forces
            )

    pred_socs = spainn.model.Socs(
            n_in = n_atom_basis,
            n_out = n_states_socs,
            socs_key = 'socs',
            n_layers = n_layers,
            n_hidden = n_hidden
            )    

    #NN potential

    nnpot = spk.model.NeuralNetworkPotential(
            representation = rep,
            input_modules = [pairwise_distance],
            output_modules = [pred_energy, pred_forces, pred_socs],
            input_dtype_str='float32',
            do_postprocessing=True,
            postprocessors=[
                spk.transform.CastTo64(),
                spk.transform.AddOffsets(spainn.SPAINN.energy, add_mean = offset, add_atomrefs = atom_ref),
                ]
            )


    #loss function 

    output_energy = spk.task.ModelOutput(
            name = spainn.SPAINN.energy,
            loss_fn = torch.nn.MSELoss(),
            loss_weight = en_loss_weight,
            metrics={
                "MAE": torchmetrics.MeanAbsoluteError(),
                }
            )
        
    output_forces = spk.task.ModelOutput(
            name = spainn.SPAINN.forces,
            loss_fn = torch.nn.MSELoss(),
            loss_weight = (1 - en_loss_weight),
            metrics={
                "MAE": torchmetrics.MeanAbsoluteError(),
                }
            )

    output_socs = spk.task.ModelOutput(
            name = 'socs',
            loss_fn = spainn.loss.PhaseLossComplex(),
            loss_weight = 0, #to be adjusted!!!
            metrics={
                 "MAE": spainn.metric.PhaseMAE(),
#                "MAE": torchmetrics.MeanAbsoluteError(),
                }
            )



    #task

    task = spk.task.AtomisticTask(
            model = nnpot,
            outputs = [output_energy, output_forces, output_socs],
            optimizer_cls = torch.optim.AdamW,
            optimizer_args = {"lr": 1e-4},
            scheduler_monitor = "val_loss"
            )

    #callback: to be checked

    callbacks = [
            spk.train.ModelCheckpoint(
                model_path = os.path.join(model_dir, "best_model_E_F_S"),
                save_last = True,
                save_top_k = 1,
                monitor = "val_loss"
                )
            ]

    #trainer

    import warnings; warnings.simplefilter('ignore')
    trainer = pl.Trainer(
            log_every_n_steps = 1,
            callbacks = callbacks,
            logger = pl.loggers.TensorBoardLogger(save_dir = model_dir),
            default_root_dir = model_dir,
            max_epochs = epochs
            )

    trainer.fit(task, datamodule=data_module)

    return None

def train_en(database, model_dir, representation, n_atom_basis, cutoff, n_interactions, n_layers, n_hidden, basis_rep, rbf_size, batch, train_split, val_split, epochs, offset, atom_ref):

    #connect to database
    db = connect(database)

    #extract number of states
    n_states = len(db[1].data['energy'][0])

    #create model directory
    os.makedirs(model_dir, exist_ok=True)


    #prepare data
    data_module = spainn.SPAINN(
            n_states = n_states, 
            n_nacs = 0,
            n_rmes = 0,
            datapath = database, 
            batch_size = batch, 
            num_train = train_split, 
            num_val = val_split, 
            split_file = os.path.join(model_dir, 'split.npz'),
            splitting=spk.data.splitting.RandomSplit(),
            load_properties=['energy'],
            transforms=[
                spk.transform.RemoveOffsets(spainn.SPAINN.energy, remove_mean = offset, remove_atomrefs = atom_ref),
                spk.transform.ASENeighborList(cutoff = cutoff),
                spk.transform.CastTo32(),
                ],
            )

    # setup
    data_module.prepare_data()
    data_module.setup()

    #calculates pairwise distances between atoms
    pairwise_distance = spk.atomistic.PairwiseDistances()

    # SchNet Representation
    if basis_rep == 'gaussian':
        radial_basis = spk.nn.GaussianRBF(n_rbf = rbf_size, cutoff = cutoff)
    elif basis_rep == 'bessel':
        radial_basis = spk.nn.BesselRBF(n_rbf = rbf_size, cutoff = cutoff)

    if representation == 'schnet':    

           rep = spk.representation.SchNet(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )

    elif representation == 'painn':

           rep = spk.representation.PaiNN(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )           

    # output models
    pred_energy = spainn.Atomwise(
            n_in = n_atom_basis,
            n_out = n_states,
            output_key = spainn.SPAINN.energy,
            n_layers = n_layers,
            n_hidden = n_hidden
            ) 


    #NN potential

    nnpot = spk.model.NeuralNetworkPotential(
            representation = rep,
            input_modules = [pairwise_distance],
            output_modules = [pred_energy],
            input_dtype_str='float32',
            do_postprocessing=True,
            postprocessors=[
                spk.transform.CastTo64(),
                spk.transform.AddOffsets(spainn.SPAINN.energy, add_mean = offset, add_atomrefs = atom_ref),
                ]
            )


    #loss function 

    output_energy = spk.task.ModelOutput(
            name = spainn.SPAINN.energy,
            loss_fn = torch.nn.MSELoss(),
            loss_weight = 1,
            metrics={
                "MAE": torchmetrics.MeanAbsoluteError(),
                }
            )
        

    #task

    task = spk.task.AtomisticTask(
            model = nnpot,
            outputs = [output_energy],
            optimizer_cls = torch.optim.AdamW,
            optimizer_args = {"lr": 1e-4},
            scheduler_monitor = "val_loss"
            )

    #callback: to be checked

    callbacks = [
            spk.train.ModelCheckpoint(
                model_path = os.path.join(model_dir, "best_model_E"),
                save_last = True,
                save_top_k = 1,
                monitor = "val_loss"
                )
            ]

    #trainer

    import warnings; warnings.simplefilter('ignore')
    trainer = pl.Trainer(
            log_every_n_steps = 1,
            callbacks = callbacks,
            logger = pl.loggers.TensorBoardLogger(save_dir = model_dir),
            default_root_dir = model_dir,
            max_epochs = epochs
            )

    trainer.fit(task, datamodule=data_module)

    #add forces to the model after training

    model_path = os.path.join(model_dir, 'best_model_E')

    model = torch.load(model_path)

    model.output_modules.append(spainn.model.Forces()) #crucial step, append forces module

    model.model_outputs = ["energy", "forces"]

    new_model_path = os.path.join(model_dir, 'best_model_E')

    torch.save(model, new_model_path)

    return None



def train_socs(database, model_dir, representation, n_atom_basis, cutoff, n_interactions, n_layers, n_hidden, basis_rep, rbf_size, batch, train_split, val_split, epochs):

    #connect to database
    db = connect(database)

    #extract number of states
    n_states = len(db[1].data['socs'][0])

    #create model directory
    os.makedirs(model_dir, exist_ok=True)


    #prepare data
    data_module = spainn.SPAINN(
            n_states = n_states, 
            n_nacs = 0,
            n_rmes = 0,
            datapath = database, 
            batch_size = batch, 
            num_train = train_split, 
            num_val = val_split, 
            split_file = os.path.join(model_dir, 'split.npz'),
            splitting=spk.data.splitting.RandomSplit(),
            load_properties=['socs'],
            transforms=[
                #offsets are always disabled for socs
                spk.transform.ASENeighborList(cutoff = cutoff),
                spk.transform.CastTo32(),
                ],
            )

    # setup
    data_module.prepare_data()
    data_module.setup()

    #calculates pairwise distances between atoms
    pairwise_distance = spk.atomistic.PairwiseDistances()

    # SchNet Representation
    if basis_rep == 'gaussian':
        radial_basis = spk.nn.GaussianRBF(n_rbf = rbf_size, cutoff = cutoff)
    elif basis_rep == 'bessel':
        radial_basis = spk.nn.BesselRBF(n_rbf = rbf_size, cutoff = cutoff)

    if representation == 'schnet':    

           rep = spk.representation.SchNet(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )

    elif representation == 'painn':

           rep = spk.representation.PaiNN(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )           

    # output models
    pred_socs = spainn.model.Socs(
            n_in = n_atom_basis,
            n_out = n_states,
            socs_key = 'socs',
            n_layers = n_layers,
            n_hidden = n_hidden
            ) 


    #NN potential

    nnpot = spk.model.NeuralNetworkPotential(
            representation = rep,
            input_modules = [pairwise_distance],
            output_modules = [pred_socs],
            input_dtype_str='cfloat',
            do_postprocessing=True,
            postprocessors=[
                spk.transform.CastTo64()
                ]
            )


    #loss function 

    output_socs = spk.task.ModelOutput(
            name = 'socs',
            loss_fn = spainn.loss.PhaseLossComplex(),
            loss_weight = 1,
            metrics={
                 "MAE": spainn.metric.PhaseMAE(),
#                "MAE": torchmetrics.MeanAbsoluteError(),
                }
            )
        

    #task

    task = spk.task.AtomisticTask(
            model = nnpot,
            outputs = [output_socs],
            optimizer_cls = torch.optim.AdamW,
            optimizer_args = {"lr": 1e-5},
            scheduler_monitor = "val_loss"
            )

    #callback: to be checked

    callbacks = [
            spk.train.ModelCheckpoint(
                model_path = os.path.join(model_dir, "best_model_S"),
                save_last = True,
                save_top_k = 1,
                monitor = "val_loss"
                )
            ]

    #trainer

    import warnings; warnings.simplefilter('ignore')
    trainer = pl.Trainer(
            log_every_n_steps = 1,
            callbacks = callbacks,
            logger = pl.loggers.TensorBoardLogger(save_dir = model_dir),
            default_root_dir = model_dir,
            max_epochs = epochs
            )

    trainer.fit(task, datamodule=data_module)

    return None
     

def train_rmes(database, model_dir, representation, n_atom_basis, cutoff, n_interactions, n_layers, n_hidden, basis_rep, rbf_size, batch, train_split, val_split, epochs):

    #connect to database
    db = connect(database)

    #extract number of couplings
    n_rmes = len(db[1].data['rmes'][0])

    #create model directory
    os.makedirs(model_dir, exist_ok=True)


    #prepare data
    data_module = sp.SPAINN(
            n_states = 3, 
            n_nacs = 0,
            n_rmes = n_rmes,
            datapath = database, 
            batch_size = batch, 
            num_train = train_split, 
            num_val = val_split, 
            split_file = os.path.join(model_dir, 'split.npz'),
            splitting=spk.data.splitting.RandomSplit(),
            load_properties=['rmes'],
            transforms=[
                #offsets are always disabled for socs
                spk.transform.ASENeighborList(cutoff = cutoff),
                spk.transform.CastTo32(),
                ],
            )

    # setup
    data_module.prepare_data()
    data_module.setup()

    #calculates pairwise distances between atoms
    pairwise_distance = spk.atomistic.PairwiseDistances()

    # SchNet Representation
    if basis_rep == 'gaussian':
        radial_basis = spk.nn.GaussianRBF(n_rbf = rbf_size, cutoff = cutoff)
    elif basis_rep == 'bessel':
        radial_basis = spk.nn.BesselRBF(n_rbf = rbf_size, cutoff = cutoff)

    if representation == 'schnet':

           vec_rep = False

           rep = spk.representation.SchNet(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )

    elif representation == 'painn':

           vec_rep = True

           rep = spk.representation.PaiNN(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )           

    # output models
    pred_rmes = spainn.model.RME(
            n_in = n_atom_basis,
            n_out = n_rmes,
            rme_key = sp.SPAINN.rmes,
            n_layers = n_layers,
            n_hidden = n_hidden,
            use_vector_repr = vec_rep
            ) 


    #NN potential

    nnpot = spk.model.NeuralNetworkPotential(
            representation = rep,
            input_modules = [pairwise_distance],
            output_modules = [pred_rmes],
            input_dtype_str='cfloat',
            do_postprocessing=True,
            postprocessors=[
                spk.transform.CastTo64()
                ]
            )


    #loss function 

    output_rmes = spk.task.ModelOutput(
            name = sp.SPAINN.rmes,
            loss_fn = spainn.loss.PhaseLossRMEMSE(),
#            loss_fn = spainn.loss.PhaseLossMAE(),
            loss_weight = 1,
            metrics={
                "MAE": spainn.metric.PhaseMAE()
                }
            )
        

    #task

    task = spk.task.AtomisticTask(
            model = nnpot,
            outputs = [output_rmes],
            optimizer_cls = torch.optim.AdamW,
            optimizer_args = {"lr": 1e-4},
            scheduler_monitor = "val_loss"
            )

    #callback: to be checked

    callbacks = [
            spk.train.ModelCheckpoint(
                model_path = os.path.join(model_dir, "best_model_R"),
                save_last = True,
                save_top_k = 1,
                monitor = "val_loss"
                )
            ]

    #trainer

    import warnings; warnings.simplefilter('ignore')
    trainer = pl.Trainer(
            log_every_n_steps = 1,
            callbacks = callbacks,
            logger = pl.loggers.TensorBoardLogger(save_dir = model_dir),
            default_root_dir = model_dir,
            max_epochs = epochs
            )

    trainer.fit(task, datamodule=data_module)

    return None

def train_nacs(database, model_dir, representation, n_atom_basis, cutoff, n_interactions, n_layers, n_hidden, basis_rep, rbf_size, batch, train_split, val_split, epochs):

    #connect to database
    db = connect(database)

    #extract number of couplings
    n_nacs = len(db[1].data['nacs'][0])

    #extract number of atoms
    n_atoms = len(db[1].data['nacs'])

    #create model directory
    os.makedirs(model_dir, exist_ok=True)


    #prepare data
    data_module = sp.SPAINN(
            n_states = 0, 
            n_nacs = n_nacs,
            n_rmes = 0,
            datapath = database, 
            batch_size = batch, 
            num_train = train_split, 
            num_val = val_split, 
            split_file = os.path.join(model_dir, 'split.npz'),
            splitting=spk.data.splitting.RandomSplit(),
            load_properties=['nacs'],
            transforms=[
                #offsets are always disabled for socs
                spk.transform.ASENeighborList(cutoff = cutoff),
                spk.transform.CastTo32(),
                ],
            )

    # setup
    data_module.prepare_data()
    data_module.setup()

    #calculates pairwise distances between atoms
    pairwise_distance = spk.atomistic.PairwiseDistances()

    # SchNet Representation
    if basis_rep == 'gaussian':
        radial_basis = spk.nn.GaussianRBF(n_rbf = rbf_size, cutoff = cutoff)
    elif basis_rep == 'bessel':
        radial_basis = spk.nn.BesselRBF(n_rbf = rbf_size, cutoff = cutoff)

    if representation == 'schnet':

           vec_rep = False

           rep = spk.representation.SchNet(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )

    elif representation == 'painn':

           vec_rep = True

           rep = spk.representation.PaiNN(
                 n_atom_basis = n_atom_basis,
                 n_interactions = n_interactions,
                 radial_basis = radial_basis,
                 cutoff_fn = spk.nn.CosineCutoff(cutoff)
                 )           

    # output models
    pred_nacs = spainn.model.Nacs(
            n_in = n_atom_basis,
            n_out = n_nacs,
            nac_key = sp.SPAINN.nacs,
            n_layers = n_layers,
            n_hidden = n_hidden,
            use_vector_repr = vec_rep
            ) 


    #NN potential

    nnpot = spk.model.NeuralNetworkPotential(
            representation = rep,
            input_modules = [pairwise_distance],
            output_modules = [pred_nacs],
            input_dtype_str='cfloat',
            do_postprocessing=True,
            postprocessors=[
                spk.transform.CastTo64()
                ]
            )


    #loss function 

    output_nacs = spk.task.ModelOutput(
            name = sp.SPAINN.nacs,
            loss_fn = spainn.loss.PhaseLossAtomisticMSE(atoms = n_atoms),
            loss_weight = 1,
            metrics={
                "MAE": spainn.metric.PhaseAtomisticMSE(atoms = n_atoms)
                }
            )
        

    #task

    task = spk.task.AtomisticTask(
            model = nnpot,
            outputs = [output_nacs],
            optimizer_cls = torch.optim.AdamW,
            optimizer_args = {"lr": 1e-4},
            scheduler_monitor = "val_loss"
            )

    #callback: to be checked

    callbacks = [
            spk.train.ModelCheckpoint(
                model_path = os.path.join(model_dir, "best_model_N"),
                save_last = True,
                save_top_k = 1,
                monitor = "val_loss"
                )
            ]

    #trainer

    import warnings; warnings.simplefilter('ignore')
    trainer = pl.Trainer(
            log_every_n_steps = 1,
            callbacks = callbacks,
            logger = pl.loggers.TensorBoardLogger(save_dir = model_dir),
            default_root_dir = model_dir,
            max_epochs = epochs
            )

    trainer.fit(task, datamodule=data_module)

    return None



def inference_en_forc(database, model_dir, cutoff):

    import matplotlib.pyplot as plt
    import ase.io
    from schnetpack.transform import MatScipyNeighborList
    from spainn.interface import NacCalculator

    db = connect(database)

    model = os.path.join(model_dir, 'best_model_E_F')

    data = np.load(os.path.join(model_dir, 'split.npz'))

    calc = NacCalculator(
            model_file = model,
            neighbor_list=MatScipyNeighborList(cutoff = cutoff)
            )

    for dataset in ["train_idx","test_idx"]:
        energy_list=[]
        energy_list_ref=[]
        forces_list=[]
        forces_list_ref=[]

        for mol in data[dataset]:
            mol=int(mol)
            target_mol = ase.Atoms(symbols=db[mol+1].symbols, positions=db[mol+1].positions)

            # apply calculator to target molecule
            target_mol.calc = calc
            pred_mol = target_mol.get_properties(['energy','forces'])
            energy_list.append(pred_mol['energy'].flatten())
            energy_list_ref.append(db[mol+1].data['energy'].flatten())
            forces_list.append(pred_mol['forces'].flatten())
            forces_list_ref.append(db[mol+1].data['forces'].flatten())

        pred_energy=np.concatenate(energy_list,axis=0)
        ref_energy=np.concatenate(energy_list_ref,axis=0)

        pred_forces=np.concatenate(forces_list,axis=0)
        ref_forces=np.concatenate(forces_list_ref,axis=0)

        #calculate MAE
        mae = np.mean(
                np.abs(np.asarray(pred_energy).flatten()
                       - np.asarray(ref_energy).flatten()
                       ))
        #Energies
        # define plot
        plt.figure(figsize=(6, 6))
        plt.scatter(ref_energy, pred_energy, s=100.0)
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14

        # get limits of axis and aplly same for x and y-axis (square plot)
        limits = [*plt.xlim(), *plt.ylim()]
        lower_lim = min(limits)
        upper_lim = max(limits)
        plt.xlim(lower_lim, upper_lim)
        plt.ylim(lower_lim, upper_lim)

        # plot y=x line
        plt.plot([lower_lim-2.5, upper_lim+2.5], [lower_lim-2.5, upper_lim+2.5], c='k', alpha=0.2, linewidth=8, linestyle='-')

        plt.xlabel('E$_i$(ref) / Ha')
        plt.ylabel('E$_i$(NN) / Ha')

        plt.title('MAE: '+str(round(mae, 4)))

        plt.savefig(os.path.join(model_dir, f'energy_{dataset}.png'), format='png')



        #Forces
        # define plot
        plt.figure(figsize=(6, 6))
        plt.scatter(ref_forces, pred_forces, s=100.0)
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14

        # get limits of axis and aplly same for x and y-axis (square plot)
        limits = [*plt.xlim(), *plt.ylim()]
        lower_lim = min(limits)
        upper_lim = max(limits)
        plt.xlim(lower_lim, upper_lim)
        plt.ylim(lower_lim, upper_lim)

        # plot y=x line
        plt.plot([lower_lim-2.5, upper_lim+2.5], [lower_lim-2.5, upper_lim+2.5], c='k', alpha=0.2, linewidth=8, linestyle='-')

        plt.xlabel('F$_i$(ref) / (Ha/Bohr)')
        plt.ylabel('F$_i$(NN) / (Ha/Bohr)')

        plt.title('MAE: '+str(round(mae, 4)))

        plt.savefig(os.path.join(model_dir, f'forces_{dataset}.png'), format='png')

    return None
                    

def inference_en_socs(database, model_dir, cutoff):

    import matplotlib.pyplot as plt
    import ase.io
    from schnetpack.transform import MatScipyNeighborList
    from spainn.interface import NacCalculator

    db = connect(database)

    model = os.path.join(model_dir, 'best_model_E_S')

    data = np.load(os.path.join(model_dir, 'split.npz'))

    calc = NacCalculator(
            model_file = model,
            neighbor_list=MatScipyNeighborList(cutoff = cutoff)
            )

    for dataset in ["train_idx","test_idx"]:
        energy_list=[]
        energy_list_ref=[]
        socs_list=[]
        socs_list_ref=[]

        for mol in data[dataset]:
            mol=int(mol)
            target_mol = ase.Atoms(symbols=db[mol+1].symbols, positions=db[mol+1].positions)
            target_mol.calc = calc

            #number of rmes
            n_rmes = int(len(target_mol.get_properties(['socs'])['socs'][0])/3)

            # apply calculator to target molecule
            pred_mol = target_mol.get_properties(['energy','socs'])
            energy_list.append(pred_mol['energy'].flatten())
            energy_list_ref.append(db[mol+1].data['energy'].flatten())

            pred_mol_soc = pred_mol['socs'].reshape(1,n_rmes,3)
            ref_mol_soc = db[mol+1].data['socs'].reshape(1,n_rmes,3)

            for rmes in range(n_rmes):

                mae_negative = np.mean(
                        np.abs(np.asarray(ref_mol_soc[0,rmes]).flatten()
                               + np.asarray(pred_mol_soc[0,rmes]).flatten()
                               ))

                mae_positive = np.mean(
                        np.abs( np.asarray(ref_mol_soc[0,rmes]).flatten()
                               - np.asarray(pred_mol_soc[0,rmes]).flatten()
                               ))
                
                if mae_positive <= mae_negative:
                    socs_list.append(pred_mol_soc[0,rmes])
                elif mae_positive > mae_negative:
                    socs_list.append(-pred_mol_soc[0,rmes])

                socs_list_ref.append(ref_mol_soc[0,rmes])



        pred_energy=np.concatenate(energy_list,axis=0)
        ref_energy=np.concatenate(energy_list_ref,axis=0)


        pred_socs=np.concatenate(socs_list,axis=0)
        ref_socs=np.concatenate(socs_list_ref,axis=0)
        

        #calculate MAE
        mae_en = np.mean(
                np.abs(np.asarray(pred_energy).flatten()
                       - np.asarray(ref_energy).flatten()
                       ))


        mae_socs = np.mean(
                np.abs(np.asarray(pred_socs).flatten()
                       - np.asarray(ref_socs).flatten()
                       ))


        #Energies
        # define plot
        plt.figure(figsize=(6, 6))
        plt.scatter(ref_energy, pred_energy, s=100.0)
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14

        # get limits of axis and aplly same for x and y-axis (square plot)
        limits = [*plt.xlim(), *plt.ylim()]
        lower_lim = min(limits)
        upper_lim = max(limits)
        plt.xlim(lower_lim, upper_lim)
        plt.ylim(lower_lim, upper_lim)

        # plot y=x line
        plt.plot([lower_lim-2.5, upper_lim+2.5], [lower_lim-2.5, upper_lim+2.5], c='k', alpha=0.2, linewidth=8, linestyle='-')

        plt.xlabel('E$_i$(ref) / Ha')
        plt.ylabel('E$_i$(NN) / Ha')

        plt.title('MAE: '+str(round(mae_en, 4)))

        plt.savefig(os.path.join(model_dir, f'energy_{dataset}.png'), format='png')




        #socs
        # define plot
        plt.figure(figsize=(6, 6))
        plt.scatter(ref_socs, pred_socs, s=100.0)
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14

        # get limits of axis and aplly same for x and y-axis (square plot)
        limits = [*plt.xlim(), *plt.ylim()]
        lower_lim = min(limits)
        upper_lim = max(limits)
        plt.xlim(lower_lim, upper_lim)
        plt.ylim(lower_lim, upper_lim)

        # plot y=x line
        plt.plot([lower_lim-2.5, upper_lim+2.5], [lower_lim-2.5, upper_lim+2.5], c='k', alpha=0.2, linewidth=8, linestyle='-')

        plt.xlabel('socs$_i$(ref) / cm-1')
        plt.ylabel('socs$_i$(NN) / cm-1')

        plt.title('MAE: '+str(round(mae_socs, 4)))

        plt.savefig(os.path.join(model_dir, f'socs_{dataset}.png'), format='png')


    return None

def inference_en_forc_socs(database, model_dir, cutoff):

    import matplotlib.pyplot as plt
    import ase.io
    from schnetpack.transform import MatScipyNeighborList
    from spainn.interface import NacCalculator

    db = connect(database)

    model = os.path.join(model_dir, 'best_model_E_F_S')

    data = np.load(os.path.join(model_dir, 'split.npz'))

    calc = NacCalculator(
            model_file = model,
            neighbor_list=MatScipyNeighborList(cutoff = cutoff)
            )

    for dataset in ["train_idx","test_idx"]:
        energy_list=[]
        energy_list_ref=[]
        forces_list=[]
        forces_list_ref=[]
        socs_list=[]
        socs_list_ref=[]

        for mol in data[dataset]:
            mol=int(mol)
            target_mol = ase.Atoms(symbols=db[mol+1].symbols, positions=db[mol+1].positions)
            target_mol.calc = calc

            #number of rmes
            n_rmes = int(len(target_mol.get_properties(['socs'])['socs'][0])/3)

            # apply calculator to target molecule
            pred_mol = target_mol.get_properties(['energy','forces','socs'])
            energy_list.append(pred_mol['energy'].flatten())
            energy_list_ref.append(db[mol+1].data['energy'].flatten())
            forces_list.append(pred_mol['forces'].flatten())
            forces_list_ref.append(db[mol+1].data['forces'].flatten())

            pred_mol_soc = pred_mol['socs'].reshape(1,n_rmes,3)
            ref_mol_soc = db[mol+1].data['socs'].reshape(1,n_rmes,3)

            for rmes in range(n_rmes):

                mae_negative = np.mean(
                        np.abs(np.asarray(ref_mol_soc[0,rmes]).flatten()
                               + np.asarray(pred_mol_soc[0,rmes]).flatten()
                               ))

                mae_positive = np.mean(
                        np.abs( np.asarray(ref_mol_soc[0,rmes]).flatten()
                               - np.asarray(pred_mol_soc[0,rmes]).flatten()
                               ))
                
                if mae_positive <= mae_negative:
                    socs_list.append(pred_mol_soc[0,rmes])
                elif mae_positive > mae_negative:
                    socs_list.append(-pred_mol_soc[0,rmes])

                socs_list_ref.append(ref_mol_soc[0,rmes])



        pred_energy=np.concatenate(energy_list,axis=0)
        ref_energy=np.concatenate(energy_list_ref,axis=0)

        pred_forces=np.concatenate(forces_list,axis=0)
        ref_forces=np.concatenate(forces_list_ref,axis=0)

        pred_socs=np.concatenate(socs_list,axis=0)
        ref_socs=np.concatenate(socs_list_ref,axis=0)
        

        #calculate MAE
        mae_en = np.mean(
                np.abs(np.asarray(pred_energy).flatten()
                       - np.asarray(ref_energy).flatten()
                       ))

        mae_forc = np.mean(
                np.abs(np.asarray(pred_forces).flatten()
                       - np.asarray(ref_forces).flatten()
                       ))   

        mae_socs = np.mean(
                np.abs(np.asarray(pred_socs).flatten()
                       - np.asarray(ref_socs).flatten()
                       ))


        #Energies
        # define plot
        plt.figure(figsize=(6, 6))
        plt.scatter(ref_energy, pred_energy, s=100.0)
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14

        # get limits of axis and aplly same for x and y-axis (square plot)
        limits = [*plt.xlim(), *plt.ylim()]
        lower_lim = min(limits)
        upper_lim = max(limits)
        plt.xlim(lower_lim, upper_lim)
        plt.ylim(lower_lim, upper_lim)

        # plot y=x line
        plt.plot([lower_lim-2.5, upper_lim+2.5], [lower_lim-2.5, upper_lim+2.5], c='k', alpha=0.2, linewidth=8, linestyle='-')

        plt.xlabel('E$_i$(ref) / Ha')
        plt.ylabel('E$_i$(NN) / Ha')

        plt.title('MAE: '+str(round(mae_en, 4)))

        plt.savefig(os.path.join(model_dir, f'energy_{dataset}.png'), format='png')



        #Forces
        # define plot
        plt.figure(figsize=(6, 6))
        plt.scatter(ref_forces, pred_forces, s=100.0)
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14

        # get limits of axis and aplly same for x and y-axis (square plot)
        limits = [*plt.xlim(), *plt.ylim()]
        lower_lim = min(limits)
        upper_lim = max(limits)
        plt.xlim(lower_lim, upper_lim)
        plt.ylim(lower_lim, upper_lim)

        # plot y=x line
        plt.plot([lower_lim-2.5, upper_lim+2.5], [lower_lim-2.5, upper_lim+2.5], c='k', alpha=0.2, linewidth=8, linestyle='-')

        plt.xlabel('F$_i$(ref) / (Ha/Bohr)')
        plt.ylabel('F$_i$(NN) / (Ha/Bohr)')

        plt.title('MAE: '+str(round(mae_forc, 4)))

        plt.savefig(os.path.join(model_dir, f'forces_{dataset}.png'), format='png')

        #socs
        # define plot
        plt.figure(figsize=(6, 6))
        plt.scatter(ref_socs, pred_socs, s=100.0)
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14

        # get limits of axis and aplly same for x and y-axis (square plot)
        limits = [*plt.xlim(), *plt.ylim()]
        lower_lim = min(limits)
        upper_lim = max(limits)
        plt.xlim(lower_lim, upper_lim)
        plt.ylim(lower_lim, upper_lim)

        # plot y=x line
        plt.plot([lower_lim-2.5, upper_lim+2.5], [lower_lim-2.5, upper_lim+2.5], c='k', alpha=0.2, linewidth=8, linestyle='-')

        plt.xlabel('socs$_i$(ref) / (cm-1)')
        plt.ylabel('F$_i$(NN) / (cm-1)')

        plt.title('MAE: '+str(round(mae_socs, 4)))

        plt.savefig(os.path.join(model_dir, f'socs_{dataset}.png'), format='png')


    return None


def inference_en(database, model_dir, cutoff):

    import matplotlib.pyplot as plt
    import ase.io
    from schnetpack.transform import MatScipyNeighborList
    from spainn.interface import NacCalculator

    db = connect(database)

    model = os.path.join(model_dir, 'best_model_E')

    data = np.load(os.path.join(model_dir, 'split.npz'))

    calc = NacCalculator(
            model_file = model,
            neighbor_list=MatScipyNeighborList(cutoff = cutoff)
            )


        
    split_sizes = [4, 3 , 3, 3]


    for dataset in ["train_idx","test_idx"]:
        energy_list=[]
        energy_list_ref=[]
        energy_list_split=[[] for _ in split_sizes]
        energy_list_ref_split=[[] for _ in split_sizes]


        for mol in data[dataset]:
            mol=int(mol)
            target_mol = ase.Atoms(symbols=db[mol+1].symbols, positions=db[mol+1].positions)

            # apply calculator to target molecule
            target_mol.calc = calc
            pred_mol = target_mol.get_properties(['energy'])
            ref_mol = db[mol+1].data['energy'].flatten()
            energy_list.append(pred_mol['energy'].flatten())
            energy_list_ref.append(db[mol+1].data['energy'].flatten())


            en_index = 0
            for split_idx, size in enumerate(split_sizes):
                for _ in range(size):

                    energy_list_split[split_idx].append(pred_mol['energy'][en_index])
                    energy_list_ref_split[split_idx].append(ref_mol[en_index])

                    en_index+=1

        energy_list_split=[np.array(s) for s in energy_list_split]
        energy_list_ref_split= [np.array(s) for s in energy_list_ref_split]

        #calculate MAE
        mae_s = np.mean(
                 np.abs(np.asarray(energy_list_split[0]).flatten()
                       - np.asarray(energy_list_ref_split[0]).flatten()
                      ))

        mae_t = np.mean(
                 np.abs(np.asarray(energy_list_split[1]).flatten()
                       - np.asarray(energy_list_ref_split[1]).flatten()
                      ))


        mae_q = np.mean(
                 np.abs(np.asarray(energy_list_split[3]).flatten()
                       - np.asarray(energy_list_ref_split[3]).flatten()
                      ))  


        plt.figure(figsize=(7, 7))
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14


        colors = ['tab:blue', 'tab:green', 'tab:red']
        split_labels = ['S', 'T', 'Q']
        for i in range(len(split_labels)):
            plt.scatter(
                    energy_list_ref_split[i].flatten(),
                    energy_list_split[i].flatten(),
                    s=4.0,
                    alpha=0.7,
                    color=colors[i],
                    label=split_labels[i]
                    )

        all_vals = np.concatenate([np.concatenate(energy_list_ref_split), np.concatenate(energy_list_split)])    
        lims = [all_vals.min(), all_vals.max()]
        plt.plot(lims, lims, 'k--', linewidth=1)

        plt.xlabel("Reference En")
        plt.ylabel("Predicted En")
        plt.legend()

        plt.title(
            'MAE-Q: ' + str(round(mae_q, 4)) +
            ', MAE-T: ' + str(round(mae_t, 4)) +
            ', MAE-S: ' + str(round(mae_s, 4))
        )

        plt.savefig(os.path.join(model_dir, f'en_{dataset}.png'), format='png')


    return None


def inference_rmes(database, model_dir, cutoff):

    import matplotlib.pyplot as plt
    import ase.io
    from schnetpack.transform import MatScipyNeighborList
    from spainn.interface import NacCalculator

    db = connect(database)

    model = os.path.join(model_dir, 'best_model_R')

    data = np.load(os.path.join(model_dir, 'split.npz'))

    calc = NacCalculator(
            model_file = model,
            neighbor_list=MatScipyNeighborList(cutoff = cutoff)
            )

    for dataset in ["train_idx","test_idx"]:
        rmes_list=[]
        rmes_list_ref=[]

        for mol in data[dataset]:
            mol=int(mol)
            target_mol = ase.Atoms(symbols=db[mol+1].symbols, positions=db[mol+1].positions)

            # apply calculator to target molecule
            target_mol.calc = calc
            pred_mol = target_mol.get_properties(['rmes'])
            ref_mol  = db[mol+1].data['rmes']
            

            for idx, rmes in enumerate(ref_mol[0]):
                mae_negative = np.mean(rmes-pred_mol['rmes'][0][idx])
                mae_positive = np.mean(rmes+pred_mol['rmes'][0][idx])
                if np.abs(mae_negative) > np.abs(mae_positive):
                    pred_mol['rmes'][0][idx]*=-1


            rmes_list.append(pred_mol['rmes'].flatten())

            rmes_list_ref.append(db[mol+1].data['rmes'].flatten()) 

        pred_rmes = np.concatenate(rmes_list,axis=0)
        ref_rmes = np.concatenate(rmes_list_ref,axis=0)


        #calculate MAE
        mae = np.mean(
                np.abs(np.asarray(pred_rmes).flatten()
                       - np.asarray(ref_rmes).flatten()
                       ))
        #Energies
        # define plot
        plt.figure(figsize=(6, 6))
        plt.scatter(ref_rmes, pred_rmes, s=100.0)
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14

        # get limits of axis and aplly same for x and y-axis (square plot)
        limits = [*plt.xlim(), *plt.ylim()]
        lower_lim = min(limits)
        upper_lim = max(limits)
        plt.xlim(lower_lim, upper_lim)
        plt.ylim(lower_lim, upper_lim)

        # plot y=x line
        plt.plot([lower_lim-2.5, upper_lim+2.5], [lower_lim-2.5, upper_lim+2.5], c='k', alpha=0.2, linewidth=8, linestyle='-')

        plt.xlabel('RME$_i$(ref) / cm-1')
        plt.ylabel('RME$_i$(NN) / cm-1')

        plt.title('MAE: '+str(round(mae, 4)))

        plt.savefig(os.path.join(model_dir, f'rmes_{dataset}.png'), format='png')

    return None



def inference_socs(database, model_dir, cutoff):

    import matplotlib.pyplot as plt
    import ase.io
    from schnetpack.transform import MatScipyNeighborList
    from spainn.interface import NacCalculator

    db = connect(database)

    model = os.path.join(model_dir, 'best_model_S')

    data = np.load(os.path.join(model_dir, 'split.npz'))

    calc = NacCalculator(
            model_file = model,
            neighbor_list=MatScipyNeighborList(cutoff = cutoff)
            )

    for dataset in ["train_idx","test_idx"]:
        socs_list=[]
        socs_list_ref=[]

        for mol in data[dataset]:
            mol=int(mol)
            target_mol = ase.Atoms(symbols=db[mol+1].symbols, positions=db[mol+1].positions)

            # apply calculator to target molecule
            target_mol.calc = calc

            #number of rmes
            n_rmes = int(len(target_mol.get_properties(['socs'])['socs'][0])/3)

            pred_mol = target_mol.get_properties(['socs'])['socs'].reshape(1,n_rmes,3)
            ref_mol  = db[mol+1].data['socs'].reshape(1,n_rmes,3)

            for rmes in range(n_rmes):

                  mae_negative = np.mean(
                      np.abs(np.asarray(ref_mol[0,rmes]).flatten() 
                             + np.asarray(pred_mol[0,rmes]).flatten()
                             ))
                  mae_positive = np.mean(
                      np.abs( np.asarray(ref_mol[0,rmes]).flatten()
                              - np.asarray(pred_mol[0,rmes]).flatten()
                             ))
             
                  if mae_positive <= mae_negative:
                      socs_list.append(pred_mol[0,rmes])
                  elif mae_positive > mae_negative:  
                      socs_list.append(-pred_mol[0,rmes])
                  
                  socs_list_ref.append(ref_mol[0,rmes])

        pred_socs=np.concatenate(socs_list,axis=0)
        ref_socs=np.concatenate(socs_list_ref,axis=0)


       # Define interaction split: 3, 18, 15, 24
        split_sizes = [3, 18, 15, 24]
        split_labels = ['Type 1', 'Type 2', 'Type 3', 'Type 4']

        for dataset in ["train_idx", "test_idx"]:
            # Initialize lists for each interaction type
            pred_socs_split = [[] for _ in split_sizes]
            ref_socs_split = [[] for _ in split_sizes]
        
            for mol in data[dataset]:
                mol = int(mol)
                target_mol = ase.Atoms(symbols=db[mol+1].symbols, positions=db[mol+1].positions)
                target_mol.calc = calc
        
                n_rmes = int(len(target_mol.get_properties(['socs'])['socs'][0]) / 3)
                pred_mol = target_mol.get_properties(['socs'])['socs'].reshape(1, n_rmes, 3)
                ref_mol = db[mol+1].data['socs'].reshape(1, n_rmes, 3)
        
                rme_index = 0
                for split_idx, size in enumerate(split_sizes):
                    for _ in range(size):
                        ref_vec = ref_mol[0, rme_index]
                        pred_vec = pred_mol[0, rme_index]
        
                        mae_negative = np.mean(np.abs(ref_vec + pred_vec))
                        mae_positive = np.mean(np.abs(ref_vec - pred_vec))
        
                        # Adjust sign for optimal alignment
                        pred_val = pred_vec if mae_positive <= mae_negative else -pred_vec
        
                        pred_socs_split[split_idx].append(pred_val)
                        ref_socs_split[split_idx].append(ref_vec)
        
                        rme_index += 1
        
            # Convert to arrays
            pred_socs_split = [np.array(s) for s in pred_socs_split]
            ref_socs_split = [np.array(s) for s in ref_socs_split]

            
            #calculate MAE
            mae_qq = np.mean(
                     np.abs(np.asarray(pred_socs_split[0]).flatten()
                           - np.asarray(ref_socs_split[0]).flatten()
                          ))

            mae_qt = np.mean(
                     np.abs(np.asarray(pred_socs_split[1]).flatten()
                           - np.asarray(ref_socs_split[1]).flatten()
                          ))

            mae_tt = np.mean(
                     np.abs(np.asarray(pred_socs_split[2]).flatten()
                           - np.asarray(ref_socs_split[2]).flatten()
                          ))

            mae_ts = np.mean(
                     np.abs(np.asarray(pred_socs_split[3]).flatten()
                           - np.asarray(ref_socs_split[3]).flatten()
                          ))


            # Set up the plot
            plt.figure(figsize=(7, 7))
            plt.rcParams["figure.autolayout"] = True
            plt.rcParams["font.size"] = 14
    
            # Define colors and labels for interaction types
            colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
            split_labels = ['Q-Q', 'Q-T', 'T-T', 'T-S']
           
            # Plot all SOC components from all interaction types
            for i in range(len(split_labels)):
                plt.scatter(
                    ref_socs_split[i].flatten(),     # Reference SOCs
                    pred_socs_split[i].flatten(),    # Predicted SOCs
                    s=4.0,
                    alpha=0.7,
                    color=colors[i],
                    label=split_labels[i]
                )
           
            # Add parity line y = x
            all_vals = np.concatenate([np.concatenate(ref_socs_split), np.concatenate(pred_socs_split)])
            lims = [all_vals.min(), all_vals.max()]
            plt.plot(lims, lims, 'k--', linewidth=1)
            
            # Labels, legend, and grid
            plt.xlabel("Reference SOCs")
            plt.ylabel("Predicted SOCs")
            plt.legend()
     
    
   
            plt.title(
                'MAE-QQ: ' + str(round(mae_qq, 4)) +
                ', MAE-QT: ' + str(round(mae_qt, 4)) +
                '\n, MAE-TT: ' + str(round(mae_tt, 4)) +
                ', MAE-TS: ' + str(round(mae_ts, 4))
            )

            plt.savefig(os.path.join(model_dir, f'socs_{dataset}.png'), format='png')

    return None



def inference_nacs(database, model_dir, cutoff):

    import matplotlib.pyplot as plt
    import ase.io
    from schnetpack.transform import MatScipyNeighborList
    from spainn.interface import NacCalculator

    db = connect(database)

    model = os.path.join(model_dir, 'best_model_N')

    data = np.load(os.path.join(model_dir, 'split.npz'))

    calc = NacCalculator(
            model_file = model,
            neighbor_list=MatScipyNeighborList(cutoff = cutoff)
            )

    for dataset in ["train_idx","test_idx"]:
        nacs_list=[]
        nacs_list_ref=[]

        for mol in data[dataset]:
            mol=int(mol)
            target_mol = ase.Atoms(symbols=db[mol+1].symbols, positions=db[mol+1].positions)

            # apply calculator to target molecule
            target_mol.calc = calc
            pred_mol = target_mol.get_properties(['nacs'])
#            nacs_list.append(pred_mol['nacs'].flatten())
            nacs_list_ref.append(db[mol+1].data['nacs'].flatten()) 


            pred_mol = target_mol.get_properties(['nacs'])
            ref_mol  = db[mol+1].data['nacs']

            mae_negative = np.mean(
                np.abs(np.asarray(ref_mol).flatten()
                       + np.asarray(pred_mol['nacs']).flatten()
                       ))
            mae_positive = np.mean(
                np.abs( np.asarray(ref_mol).flatten()
                        - np.asarray(pred_mol['nacs']).flatten()
                       ))

            if mae_positive < mae_negative:
                nacs_list.append(pred_mol['nacs'].flatten())
            elif mae_positive > mae_negative:
                nacs_list.append(-pred_mol['nacs'].flatten())




        pred_nacs=np.concatenate(nacs_list,axis=0)
        ref_nacs=np.concatenate(nacs_list_ref,axis=0)
#        nacs_list_ref.append(ref_mol.flatten())



        #calculate MAE
        mae = np.mean(
                np.abs(np.asarray(pred_nacs).flatten()
                       - np.asarray(ref_nacs).flatten()
                       ))
        #Energies
        # define plot
        plt.figure(figsize=(5, 5))
        plt.scatter(ref_nacs, pred_nacs, s=100.0)
        plt.rcParams["figure.autolayout"] = True
        plt.rcParams["font.size"] = 14

        # get limits of axis and aplly same for x and y-axis (square plot)
        limits = [*plt.xlim(), *plt.ylim()]
        lower_lim = min(limits)
        upper_lim = max(limits)
        plt.xlim(lower_lim, upper_lim)
        plt.ylim(lower_lim, upper_lim)

        # plot y=x line
        plt.plot([lower_lim-2.5, upper_lim+2.5], [lower_lim-2.5, upper_lim+2.5], c='k', alpha=0.2, linewidth=8, linestyle='-')

        plt.xlabel('NAC$_i$(ref) (1 / Bohr)')
        plt.ylabel('NAC$_i$(NN) (1 / Bohr)')

        plt.title('MAE: '+str(round(mae, 4)))

        plt.savefig(os.path.join(model_dir, f'nacs_{dataset}.png'), format='png')

    return None
