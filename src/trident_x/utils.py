import os
import pickle
import copy
import numpy as np
import scipy

import torch
import torch.nn as nn
from torch.optim import Adam, AdamW

import poseigen_seaside.basics as se
import poseigen_seaside.metrics as mex
import poseigen_binmeths.bin_utils as bu
import poseigen_binmeths.split_utils as su
import poseigen_binmeths.harpoon as harp
import poseigen_compass as co

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

import time
import random

#===========================================================
'''General'''

_trident_seed_counter = 0

def _set_trident_seed(seed=None):
    """
    If seed is None, generate a different seed each call.
    Returns the seed used.
    """
    global _trident_seed_counter
    _trident_seed_counter += 1

    if seed is None:
        # Unique per call within process, even for rapid consecutive calls.
        seed = (time.time_ns() + os.getpid() + _trident_seed_counter) % (2**32)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    return int(seed)

#------------------------------------------

def init_mod(m, func = nn.init.kaiming_uniform_, non_linearity = 'relu'):
    
    kiamings = [nn.init.kaiming_uniform_, nn.init.kaiming_normal_]
    xaviers = [nn.init.xavier_uniform_, nn.init.xavier_normal_]
    
    if isinstance(m, nn.Conv2d):
        if func in kiamings: func(m.weight, nonlinearity=non_linearity)
        elif func in xaviers: func(m.weight, gain=nn.init.calculate_gain(non_linearity))
        else: func(m.weight)
    return

#------------------------------------------

def FindKernelSize(nums): 
    return [nums[i] - nums[i+1] + 1 for i in range(len(nums) - 1)]

def count_parameters(model): 
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def LoadTorch(pathname): 
    if pathname.endswith('.pt') != True: pathname = pathname + '.pt'
    return torch.load(pathname, weights_only = False)

def ModelFunctioning(model, dim_i, dim_o, 
                     multi_in = False):
           
    if multi_in == False: dim_i = [dim_i]
    randos = [torch.rand(*si) for si in dim_i]
    
    try: 
        out = model(*randos)
        reto = True if out.shape == dim_o else False
    except:
        reto = False
        print('Bottleneck')
        
    return reto


#=========================================================
'''Layers'''

class ReflectLayer(nn.Module): 
    def __init__(self, dims = -2):
        super().__init__()
        if dims == True: dims = [-2]
        self.ds = dims if isinstance(dims, list) else [dims]
    def forward(self, x):
        return torch.cat([x, torch.flip(x, dims = self.ds)], axis = -1)

class WWPLayer(nn.Module): 
    def __init__(self, func = nn.MaxPool2d):
        super().__init__()
        self.func = func
    def forward(self, x):
        return self.func((1,2))(x)


class take_first_pool(nn.Module):
    """Keep the first position of each reverse-aligned L window."""

    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False):
        super().__init__()
        self.kernel_size = self._pair(kernel_size)
        self.stride = self._pair(stride if stride is not None else kernel_size)
        self.padding = self._pair(padding)
        if any(value != 0 for value in self.padding):
            raise ValueError("take_first_pool does not support padding.")
        if self.kernel_size[0] != self.stride[0]:
            raise ValueError("take_first_pool requires matching L window and stride.")
        if self.kernel_size[1] != 1 or self.stride[1] != 1:
            raise ValueError("take_first_pool only pools along the L dimension.")
        self.ceil_mode = ceil_mode

    @staticmethod
    def _pair(value):
        if isinstance(value, int):
            return (value, value)
        return tuple(value)

    def forward(self, x):
        if self.ceil_mode:
            output_length = (x.shape[2] + self.stride[0] - 1) // self.stride[0]
        else:
            output_length = x.shape[2] // self.stride[0]
        positions = torch.arange(output_length, device=x.device) * self.stride[0]
        return x.index_select(2, positions)


class FlipLayer(nn.Module):

    #ONLY WORKS FOR TRIDENT FORMAT: (Num, Filters, LENGTH, WIDTH)

    def __init__(self):
        super().__init__()
    def forward(self, x):
        return torch.stack([x[:,:,:,0], torch.flip(x[:,:,:,1], [-1])], axis = -1)

class SubtractLayer(nn.Module): 
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x[:, [0]] - x[:, [1]]

class DivideLayer(nn.Module): 
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x[:, [0]] / x[:, [1]]

#------------------------------------------
'''Activation Functions'''

class PseudoReLU(nn.Module): 
    def __init__(self, pseudo = 0):
        super().__init__()
        self.pseudo = pseudo
        self.ReLU = nn.ReLU()
    def forward(self, x):
        return self.ReLU(x) + self.pseudo

class ExpAct(nn.Module): 
    def __init__(self, relit = False, pseudo = 0):
        super().__init__()
        self.e = 2.718281828459045

        self.psu = pseudo

        if relit: 
            self.relf = nn.ReLU()
            self.relv = 1
        
        else: 
            self.relf = nn.Identity()
            self.relv = 0

    def forward(self, x):
        return ((self.e ** (self.relf(x))) - self.relv) + self.psu
    
#------------------------------------------
'''Asinh Activation Functions'''

class AsinhAct(nn.Module): 
    def __init__(self, pseudo = 0):
        super().__init__()
        self.pseudo = pseudo
    
    def forward(self, x):
        return torch.asinh(x) + self.pseudo
    

class AsinhAct_L(nn.Module):
    def __init__(self, m_init=1.0, s_init=0.0):
        super().__init__()
        self.m = nn.Parameter(torch.tensor(m_init, dtype=torch.float))
        self.s = nn.Parameter(torch.tensor(s_init, dtype=torch.float))

    def forward(self, x):
        return self.m * torch.asinh(x) + self.s

class LeakyAsinhAct(nn.Module):
    def __init__(self, negative_slope = 0.01, pseudo = 0):
        super().__init__()
        self.negative_slope = negative_slope
        self.pseudo = pseudo
    
    def forward(self, x):
        return torch.where(x >= 0, torch.asinh(x), self.negative_slope * x) + self.pseudo
    


#=========================================================
'''Predictors'''

def TridentPredictor(model, Xdatas, batchsize, flips = None, avg_flips = False):
    #Xdatas == a list of inputs for a model
    #added flips where it will add the flips to the end 

    if isinstance(model, str): model = LoadTorch(model)
        
    if isinstance(Xdatas, list) == False: Xdatas = [Xdatas]
    if torch.is_tensor(Xdatas[0]) == False: Xdatas = [torch.from_numpy(d) for d in Xdatas]

    model = model.to(device) #may need work here

    epo_p = 2 if flips != None else 1

    plength = len(Xdatas[0])
    p_ns = np.append(np.arange(0, plength, batchsize),plength)
    
    preds = []
    with torch.no_grad():
        model.eval()

        for yt in range(epo_p):

            rf = -1 if yt == 1 else 1 

            for b in range(len(p_ns)-1): 
                
                sel0, sel1 = p_ns[b], p_ns[b+1]
                
                Xs = [d[sel0:sel1] for d in Xdatas]

                if flips != None and rf == -1: Xs = BatchFlipper(Xs, flips)

                Xs = [xa.to(device, dtype = torch.float) for xa in Xs]
                
                preds.append(model(*Xs).cpu().detach().numpy())
            
    
    preds = np.vstack(preds)
    if flips != None and avg_flips: 
        lendiv = len(preds) // 2
        preds1, preds2 = preds[:lendiv], preds[lendiv:]
        preds = (preds1 + preds2) / 2
    
    return preds

def WeightedPreds(folder, weights, repeats = 10, ext = '_Preds'):
    preds_all = np.array([se.PickleLoad(folder + f'0_{x}' + ext) for x in range(repeats)])
    weights_rs = np.array(weights)[:repeats].reshape(-1, *([1] * (len(preds_all.shape)-1)))
    preds_weighted = np.sum(preds_all * weights_rs, axis = 0) / np.sum(weights)
    return preds_weighted

def TridentPredMulti(mod, Xs, 
                     flips = None, avg_flips = False, 
                     batchsize = 128, pn_preds = None,
                     rewrite = False): 
    
    if mod is not None: 
        if isinstance(mod, list) == False: mod = [mod]
    if pn_preds is not None: 
        if isinstance(pn_preds, list) == False: pn_preds = [pn_preds]

        preds = []
        for mo, pp in zip(mod, pn_preds): 
            if os.path.isfile(pp) and rewrite is False:
                predx = se.PickleLoad(pp)
            else: 
                predx = TridentPredictor(mo, Xs, flips = flips, avg_flips=avg_flips,
                                          batchsize = batchsize)
                se.PickleDump(predx, pp)
            
            preds.append(predx)
        
    else:
        preds = [TridentPredictor(mo, Xs, flips = flips, avg_flips=avg_flips,
                                  batchsize = batchsize) for mo in mod]
    
    if len(preds) == 1: preds = preds[0]
    else: 
        preds = np.stack(preds, axis = 0).mean(axis = 0)
    
    return preds

#===========================================================
'''Trident Data'''

def SynthDataGen(model,
                 num_obs = 100000,
                 shape_in = (10, 1, 1),
                 shape_out = (1, 1, 1), 
                 bounds = (-1, 1),
                 noise = 1, #means 0.5 standard deviation bounds for noise sampling
                 batchsize = 256): 
        
    X = np.random.uniform(bounds[0], bounds[1], size = (num_obs, *shape_in))

    #X = np.random.rand(num_obs, *shape_in)
    Y = TridentPredictor(model, X, batchsize = batchsize).reshape((num_obs, *shape_out))
    #plt.hist(Y.reshape(-1), alpha = 0.5)

    if noise is not None: 
        mean,std = (f(Y) for f in (np.mean, np.std))
        print(mean, std)
        noise = scipy.stats.truncnorm.rvs(a = -noise, b = noise, loc = 0, scale = std, 
                                          size = (num_obs, *shape_out))
        
        #plt.hist(noise.reshape(-1), alpha = 0.5)
        #plt.scatter(*[x.reshape(-1)[::10] for x in [Y, Y+noise]])

        Y = Y+noise

        #plt.hist(Y.reshape(-1), alpha = 0.5)

    return X,Y

def TridentWindow(inp, size): 
    ''' returns shape of (N, num_win, num signals, length, width) '''
    ST = np.lib.stride_tricks.sliding_window_view
    winshape = (inp.shape[1], size, inp.shape[-1])
    sig_win = ST(inp, (1, *winshape))
    sig_win_rs = sig_win[:, 0, :, 0, 0]
    return sig_win_rs

#===========================================================
'''Model Analysis'''

def FeatExtract(model, layer_name, inp, batchsize = 256): 
    #from pytorch forums 

    if isinstance(model, str): model = LoadTorch(model)

    model.to(device)
    model = model.eval()

    if isinstance(inp, list) is False: inp = [inp]
    
    if torch.is_tensor(inp[0]) == False: 
        inp = [torch.from_numpy(ix) for ix in inp]

    rem = len(inp[0]) % batchsize
    num_batches = (len(inp[0]) // batchsize) + rem

    activation = {}
    def get_activation(layer_name):
        def hook(model, input, output):
            activation[layer_name] = output.detach().cpu().numpy()
        return hook
    
    alls = []

    for nb in np.arange(num_batches): 
        first = nb * batchsize 
        batch = [ix[first: first + batchsize].to(device, dtype = torch.float) for ix in inp]

        getattr(model, layer_name).register_forward_hook(get_activation(layer_name))
        _ = model(*batch)
        alls.append(activation[layer_name])
    
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    
    return np.vstack(alls)


#===========================================================
'''Trainers'''

def trident_loss_mode_default(): return [mex.AError, {'expo': 2}]

def norunmet_maker(Ls, metrics_mode, 
                   bino = False): 
    #bino == a boolean 
    
    Ls_stacked = [np.vstack([l[i] for l in Ls]) for i in range(len(Ls[0]))]
    if bino == False: 
        yhat, yb, w = Ls_stacked
        mm_args = metrics_mode[1]
    else: 
        yhat, yb, w, binz = Ls_stacked
        mm_args = {'bind': binz, **metrics_mode[1]}

    if isinstance(Ls[0][2], int): w = 1 # W == IN THE 3rd HERE
    
    return metrics_mode[0](yhat, yb, weights = w, **mm_args) 

def BatchFlipper(Xs, flips): 
    return [torch.flip(X, dims = F) if F != None else X for X, F in zip(Xs, flips)]


def _normalize_mirror(mirror, inps):
    if mirror is None or mirror is False:
        return None
    if mirror is True:
        mirror_tracks = True
    elif isinstance(mirror, list):
        if not mirror or any(
            isinstance(track, (bool, np.bool_))
            or not isinstance(track, (int, np.integer))
            for track in mirror
        ):
            raise ValueError("mirror must be True, False, or a non-empty list of track indices.")
        if len(set(mirror)) != len(mirror):
            raise ValueError("mirror track indices must be unique.")
        mirror_tracks = tuple(int(track) for track in mirror)
    else:
        raise TypeError("mirror must be True, False, None, or a list of track indices.")

    for inp in inps:
        if inp.ndim < 2:
            raise ValueError("Mirrored inputs must have a track dimension at axis 1.")
        if mirror_tracks is not True and any(track < 0 or track >= inp.shape[1] for track in mirror_tracks):
            raise ValueError(
                f"mirror track indices {mirror_tracks} are outside input track dimension {inp.shape[1]}."
            )
    return mirror_tracks


def _mirror_inputs(inps, mirror_tracks):
    if mirror_tracks is True:
        return [-inp for inp in inps]

    mirrored = []
    for inp in inps:
        mirrored_inp = inp.clone()
        track_indices = torch.as_tensor(mirror_tracks, device=inp.device, dtype=torch.long)
        mirrored_inp[:, track_indices] = -mirrored_inp[:, track_indices]
        mirrored.append(mirrored_inp)
    return mirrored


def _take_examples(values, indices):
    if values is None:
        return None
    if torch.is_tensor(values):
        indices = torch.as_tensor(indices, device=values.device, dtype=torch.long)
        return values.index_select(0, indices)
    return values[indices]


def _concat_examples(first, second):
    if first is None:
        return None
    if torch.is_tensor(first):
        return torch.cat((first, second), dim=0)
    return np.concatenate((first, second), axis=0)


def _permute_examples(values, order):
    if values is None:
        return None
    return _take_examples(values, order)


def _flip_inputs_by_sample(inps, flips, flip_flags):
    if flip_flags is None:
        return inps

    flipped_rows = np.flatnonzero(np.asarray(flip_flags) == -1)
    if flipped_rows.size == 0:
        return inps

    result = []
    for inp, dims in zip(inps, flips):
        if dims is None:
            result.append(inp)
            continue
        row_indices = torch.as_tensor(flipped_rows, device=inp.device, dtype=torch.long)
        flipped_inp = inp.clone()
        flipped_inp[row_indices] = torch.flip(
            inp.index_select(0, row_indices), dims=dims
        )
        result.append(flipped_inp)
    return result


def IndivFlipper(Xs, flips, indivflip): 
    #indivflip == a list of 1 or -1 to indicate whether to flip it or not
    
    for X, F in zip(Xs, flips):
        if F != None: 
            X[indivflip == -1] = torch.flip(X[indivflip == -1], dims = F)

    return Xs


def BatchMaker(trange, trem, tspl, batchsize,
               falip, sepflips, indivflips,
               WBG, use_harp, tweights, tbatchs):


    fidx = None

    if WBG == None:
        scramble = np.hstack([np.random.permutation(trange), 
                              np.random.choice(trange, trem, replace = True)]).reshape(-1, batchsize)
            
    else: 

        if use_harp:
            scramble = harp.Harpoon(tweights, select = batchsize,
                                    repeat = tbatchs, custidx = None)
        else: 
            scramble = np.stack([np.random.choice(trange, size = batchsize, replace = False, p = tweights) 
                                    for _ in range(tbatchs)], 0)
            
    tidx = [tspl[h] for h in scramble]
            
    if indivflips: 
        
        fidx = [falip[h] for h in scramble]
    
    if sepflips:

        tidx = tidx * 2

        batchscram = np.random.permutation(np.arange(tbatchs * 2))

        tidx = [tidx[bs] for bs in batchscram]

        fidx = [falip[bs] for bs in batchscram]
    
    return tidx, fidx


def EpochUndersampler(obs_weight, EUS, Split, indivflips, batchsize, tbatch_prop):

    subs_mode = [se.SubSample_Random, {'weights': True}]

    if obs_weight is not None:
        obs_weight = np.array(obs_weight).reshape(-1) #just in case
        if isinstance(obs_weight[0], np.integer): 
            subs_mode = [se.SubSample_Select, {'select_mode': [harp.Harpoon, {}]}]
        
        else: 
            subs_mode = [se.SubSample_Random, {'weights': obs_weight}]

    else: 
        obs_weight = np.ones(len(np.hstack(Split)))
        
    
    new_split = su.SubSplitGen(obs_weight, Split, onlyfirst = True, proportion = EUS,
                               subsample_mode = subs_mode)
    
    new_tspl = new_split[0]
    if indivflips: new_tspl = np.hstack([new_tspl, new_tspl])
    new_tlength = len(new_tspl)
    new_trem = batchsize - (new_tlength % batchsize)
    
    new_trange = np.arange(new_tlength)
    new_tbatchs = int(((new_tlength + new_trem) // batchsize) * tbatch_prop)

    new_xof = new_tlength // 2 if indivflips else new_tbatchs
    new_falip = np.hstack([np.repeat(1, new_xof), np.repeat(-1, new_xof)])

    return [new_split, new_tspl, new_trem, new_trange, new_tbatchs, new_falip]


def _all_same_outputs(pred_mbs):
    if torch.is_tensor(pred_mbs):
        flat = pred_mbs.reshape(-1)
        return bool(flat.numel() > 0 and torch.all(flat == flat[0]).item())
    arr = np.asarray(pred_mbs)
    flat = arr.reshape(-1)
    return bool(flat.size > 0 and np.all(flat == flat[0]))


def EndEpoch(
    *,
    model, metrics, e, best, counter, smallest,
    pnMo, pnMe, pn, patience,
    pred_mbs, duds, mod_init_mode,
    statusprints, savebytrain, poors
):
    stop = False

    if e <= 1:
        best = np.nan_to_num(metrics["Validation"][e])

    val = metrics["Validation"][e]
    improved = best > val if smallest else best < val

    if improved or e <= 1:
        best = val
        counter = 0
        torch.save(model, pnMo)

    elif _all_same_outputs(pred_mbs):
        print("SAME OUTPUTS")
        if duds > 0 and mod_init_mode is not None:
            maybe_model = mod_init_mode[0](model, **mod_init_mode[1])
            if maybe_model is not None:
                model = maybe_model
            counter = 0
            duds -= 1
            print(f"MODEL RESET, REMAINING DUDS: {duds}")
        else:
            print("POOR MODEL, TERMINATED")
            counter = patience
            stop = True

    elif e > 0 and metrics["Validation"][e] == metrics["Validation"][e - 1]:
        print("STUCK")
        print("POOR MODEL, TERMINATED")
        counter = patience
        stop = True

    else:
        counter += 1

    if statusprints is not None and e % statusprints == 0:
        print(f"E {e+1} Training: {metrics['Train'][e]} Validation: {val} Counter {counter}")

    if savebytrain:
        pnMo_train = pn + "_Mod_TRAIN.pt"
        best_train = np.nanmin(metrics["Train"]) if smallest else np.nanmax(metrics["Train"])
        if metrics["Train"][e] == best_train:
            torch.save(model, pnMo_train)

    if poors is not None and e >= poors[0] - 1:
        cuti = val >= poors[1] if smallest else val <= poors[1]
        if cuti:
            print("POOR MODEL, TERMINATED")
            counter = patience
            stop = True
        
    if stop: metrics["terminated"] = True

    # Save duds for pickup
    metrics["duds"] = int(duds)
    
    se.PickleDump(metrics, pnMe)

    return model, best, counter, duds, stop


def TridentTrainer(
    
    model, 
    inps, out, 
    out_std = None, out_weights = None, 
    out_bind = None,
    Split = None, 
    
    EUS = None, obs_weight = None, 
    weights_mode = None, weights_bind = True,
    WBG = None, harp = False,

    mod_init_mode = None, duds = 0, poors = None,

    dtypo = torch.float,

    flips = None, indivflips = False,
    loss_mode = trident_loss_mode_default(), loss_bind = False, 
    metrics_mode = None, smallest = None, trainmetrics = False,
    tbatch_prop = 1.0, 
    batchsize = 128, batchsize_infer = None, opt = Adam, learningrate = 0.001, maxepochs = 20, patience = 5, 
    pathname = None, statusprints = True, returnmodel = False, pickup = False,
    savebytrain = False,  seed = None, mirror = False,
    OEN_train = None, OEN_groups = None, OEN_times = None
    ): 

    seed_used = _set_trident_seed(seed)
    shape_warning_emitted = False

    '''
    Added batchsize_inter so that the batchsizes for inference can be different than training      
    mirror=True negates every input track; a list selects input track indices.
    Mirrored examples also negate all output tracks and are shuffled into training batches.
    '''

    if batchsize_infer is None: batchsize_infer = batchsize
    
    # THIS IS VERSION 2 OF THE TRAINER_BASIC!!!!!!!!!!!!!!!!!!!!!!!!!!! 

    #25-04-30 MODIFICAITON: 
        # duds_mode is now mod_init_mode.
        # Use mod_init_mode to initialize model. 

        # ADDED POORS: a list of [EPOCH THRESHOLD, PERFORM THRESHOLD]
            # Checks the peformance of every epoch aftger epoch threhsold. 
            # If its bad, it terminates. 

    ########################################################################################

    # FOR RIGHT NOW, THERE ARE NO TRAINING METRICS AND NO RUNNING METRICS. 
    # I COULD DO TRAINMETRICS BUT NO RUNNING METRICS. 

    # ADDING DUDS WHERE YOU HAVE DUD NUMBER OF TRIES TO RESET PARAMS. 

    if statusprints == True: statusprints = 1
    if statusprints == False: statusprints = None

    runningmetrics = False
    collectpredictions = False

    ########################################################################################


    if isinstance(inps, list) is False: inps = [inps]
    mirror_tracks = _normalize_mirror(mirror, inps)
    if (OEN_groups is None) != (OEN_times is None):
        raise ValueError("OEN_groups and OEN_times must be provided together.")
    if OEN_groups is not None:
        OEN_groups = np.asarray(OEN_groups)
        OEN_times = np.asarray(OEN_times)
        if (
            OEN_groups.ndim != 1
            or OEN_times.ndim != 1
            or OEN_groups.size != len(out)
            or OEN_times.size != len(out)
        ):
            raise ValueError(
                "OEN_groups and OEN_times must be one-dimensional and align with out."
            )
    if OEN_train is not None and OEN_groups is None:
        raise ValueError(
            "Per-group OEN sampling requires OEN_groups and OEN_times."
        )

    if metrics_mode == None: metrics_mode = loss_mode
    if smallest == None: smallest = se.metrics_smallest[metrics_mode[0]]

    if duds is None: duds = 0
    
    metrics = {'Train': [], 'Validation': [], 'duds': int(duds)}
    counter = 0
    e = 0
    
    ##########################################
    
    pn = pathname
    if pathname == None: 
        pn = 'Temp_TB_' + str(np.random.randint(100000, 999999))
        pickup = False
    
    pnMo, pnMe = pn + '_Mod.pt', pn + '_Met.p'

    if pickup and os.path.isfile(pnMe):
        try:
            metrics = pickle.load(open(pnMe, 'rb'))
            duds = int(metrics.get('duds', duds))
            metrics['duds'] = duds
            model = LoadTorch(pnMo)
            f = np.nanargmin if smallest else np.nanargmax
            bestat = f(metrics['Validation'])
            counter = len(metrics['Validation']) - bestat - 1
            best = metrics['Validation'][bestat]
            e = len(metrics['Validation']) - 1
        except Exception as ex:
            print(f"failed at : {pnMe}")
            metrics = {'Train': [], 'Validation': [], 'duds': int(duds)}
            counter = 0
            e = 0
            best = np.inf if smallest else -np.inf
            if mod_init_mode is not None:
                print('Reinitializing model due to failed load.')
                model = mod_init_mode[0](model, **mod_init_mode[1])
        
        if metrics.get('terminated', False):
            print('Was previously terminated')
            return (metrics, model) if returnmodel else metrics
    ##########################################
    
    torch.set_printoptions(precision=6)
    
    model = model.to(device)
    optimizer = opt(model.parameters(), lr = learningrate)

    if isinstance(flips, list) and len(flips) < len(inps):  
        if len(flips) < len(inps): 
            flips = flips + [None] * (len(inps) - len(flips))

    sepflips = False
    if flips == None: 
        indivflips = False
    elif indivflips == False: sepflips = True

    epo_v = 2 if flips != None else 1

    tspl, vspl = Split[0], Split[1]
    
    if indivflips:
        tspl = np.hstack([tspl, tspl]) #now we doubled it by itself        

    tlength,vlength = (len(x) for x in [tspl, vspl])
    trem = batchsize - (tlength % batchsize)
    glength = tlength + trem
    t_ns, v_ns = (np.append(np.arange(0, y, batchsize_infer),y) for y in [tlength,vlength])

    trange = np.arange(tlength)
    tbatchs = int(((tlength + trem) // batchsize) * tbatch_prop)

    xof = tlength // 2 if indivflips else tbatchs
    falip = np.hstack([np.repeat(1, xof), 
                       np.repeat(-1, xof)])
    
    if WBG != None: 
        collectpredictions = False
        tweights = np.array(WBG)[Split[0]]
        if indivflips: tweights = np.hstack([tweights, tweights])
        if harp == False: tweights = tweights / np.sum(tweights) #now we doing weighted batch gen
    else: tweights = None
    
    ##########################################
    
    if trainmetrics != True: collectpredictions = False
    
    if torch.is_tensor(inps[0]) == False: 

        inps = [torch.from_numpy(d) for d in inps]
        out = torch.from_numpy(out)
        if out_std is not None: out_std = torch.from_numpy(out_std)
        if out_weights is not None: out_weights = torch.from_numpy(out_weights)
        #if out_bind is not None: out_bind = torch.from_numpy(out_bind)
        
    ##########################################

    if out_bind is None: 
        loss_bind = False
        weights_bind = False

    if out_weights is not None: weights_mode = None

    tpack = [Split, tspl, trem, trange, tbatchs, falip]


    def BatchData(batchidx, inps, out, out_std, out_weights, out_bind): 
        
        inps_b = [_take_examples(inp, batchidx) for inp in inps]
        outers = []
        for outx in [out, out_std, out_weights, out_bind]: 
            if outx is not None: outers.append(_take_examples(outx, batchidx))
            else: outers.append(None)
            
        return inps_b, *outers
    

    while counter < patience - 1 and e < maxepochs - 1: 

        if EUS != None: 
            tpack = EpochUndersampler(obs_weight, EUS, Split, indivflips, batchsize, tbatch_prop)

        zSplit, ztspl, ztrem, ztrange, ztbatchs, zfalip = tpack
        ztweights = tweights
        if OEN_train is not None:
            sampled_indices = _sample_one_per_grouped_chunk(
                zSplit[0], OEN_groups, OEN_times, OEN_train
            )
            zSplit = [sampled_indices, zSplit[1]]
            ztspl = (
                np.hstack([sampled_indices, sampled_indices])
                if indivflips else sampled_indices
            )
            ztlength = len(ztspl)
            ztrem = batchsize - (ztlength % batchsize)
            ztrange = np.arange(ztlength)
            ztbatchs = int(((ztlength + ztrem) // batchsize) * tbatch_prop)
            zxof = ztlength // 2 if indivflips else ztbatchs
            zfalip = np.hstack([
                np.repeat(1, zxof),
                np.repeat(-1, zxof),
            ])
            if WBG is not None:
                ztweights = np.asarray(WBG)[sampled_indices]
                if indivflips:
                    ztweights = np.hstack([ztweights, ztweights])
                if not harp:
                    ztweights = ztweights / np.sum(ztweights)

        if weights_mode != None:
            weitarg = out_bind if weights_bind else out
        
            out_weights = weights_mode[0](weitarg, onlyidx = zSplit[0], #only the training set of the [new] split. 
                                                   **weights_mode[1])
            out_weights = torch.from_numpy(out_weights)


        tidx, fidx = BatchMaker(ztrange, ztrem, ztspl, batchsize, 
                                zfalip, sepflips, indivflips, 
                                WBG, harp, ztweights, ztbatchs)

        epoch_inps, epoch_out = inps, out
        epoch_std, epoch_weights, epoch_bind = out_std, out_weights, out_bind
        if mirror_tracks is not None:
            base_indices = np.concatenate(tidx)
            if base_indices.size == 0:
                raise ValueError("Cannot create mirror augmentations from an empty training epoch.")
            if fidx is None:
                base_flip_flags = None
            elif indivflips:
                base_flip_flags = np.concatenate(fidx)
            else:
                base_flip_flags = np.concatenate([
                    np.full(len(batch), flip_flag, dtype=np.int8)
                    for batch, flip_flag in zip(tidx, fidx)
                ])

            base_inps = [_take_examples(inp, base_indices) for inp in inps]
            if flips is not None:
                base_inps = _flip_inputs_by_sample(base_inps, flips, base_flip_flags)
            base_out = _take_examples(out, base_indices)
            base_std = _take_examples(out_std, base_indices)
            base_weights = _take_examples(out_weights, base_indices)
            base_bind = _take_examples(out_bind, base_indices)

            mirrored_inps = _mirror_inputs(base_inps, mirror_tracks)
            epoch_inps = [
                _concat_examples(original, mirrored)
                for original, mirrored in zip(base_inps, mirrored_inps)
            ]
            epoch_out = _concat_examples(base_out, -base_out)
            epoch_std = _concat_examples(base_std, base_std)
            epoch_weights = _concat_examples(base_weights, base_weights)
            epoch_bind = _concat_examples(base_bind, base_bind)

            order = np.random.permutation(len(epoch_out))
            epoch_inps = [_permute_examples(inp, order) for inp in epoch_inps]
            epoch_out = _permute_examples(epoch_out, order)
            epoch_std = _permute_examples(epoch_std, order)
            epoch_weights = _permute_examples(epoch_weights, order)
            epoch_bind = _permute_examples(epoch_bind, order)
            tidx = [
                order[start:start + batchsize]
                for start in range(0, order.size, batchsize)
            ]
            fidx = None
            tra_out, tra_bind = epoch_out, epoch_bind

        model.train()

        for ib, b, in enumerate(tidx):

            inps_b, out_b, out_std_b, out_weights_b, out_bind_b = BatchData(
                b, epoch_inps, epoch_out, epoch_std, epoch_weights, epoch_bind
            )

            if flips != None and mirror_tracks is None:
                if indivflips: 
                    inps_b = IndivFlipper(inps_b, flips, fidx[ib])
                elif fidx[ib] == -1: inps_b = BatchFlipper(inps_b, flips)
            
            inps_b = [xa.to(device, dtype = dtypo) for xa in inps_b]

            out_b = out_b.to(device, dtype = dtypo)
    
            lm_args = copy.deepcopy(loss_mode[1])
            if out_weights_b is not None: lm_args.update({'weights': out_weights_b.to(device, dtype = dtypo)})
            if out_bind_b is not None and loss_bind: lm_args.update({'bind': out_bind_b})
            if out_std_b is not None: lm_args.update({'std': out_std_b.to(device, dtype = dtypo)})


            #------------------------------------------------

            optimizer.zero_grad()

            pred_b = model(*inps_b)

            loss = loss_mode[0](pred_b, out_b, **lm_args)

            loss.backward()
            optimizer.step()
            
            if not shape_warning_emitted and pred_b.shape != out_b.shape:
                print(f'WARNING: SHAPES DONT MATCH! Actual {out_b.shape}, Pred {pred_b.shape}')
                shape_warning_emitted = True

            #------------------------------------------------
        
        if trainmetrics == False: metrics['Train'].append(np.nan)


        with torch.no_grad():
            model.eval()
            
            q = [[t_ns, 'Train', tlength, Split[0]], [v_ns, 'Validation', vlength, Split[1]]]
            a = 0 if trainmetrics and collectpredictions != True else 1
            
            for iu, u in enumerate(q[a:]): 

                metbatches = []

                for yt in range(epo_v):

                    #for metrics, you dont need to do random flipping, you do can do it one at a time
                    #also, no need to do indiv flipping either. 

                    rf = -1 if yt == 1 else 1 

                    for m in range(len(u[0])-1):
                        
                        sel0, sel1 = u[0][m], u[0][m+1]
                        b = u[3][sel0:sel1]

                        inps_b, out_b, out_std_b, out_weights_b, out_bind_b = BatchData(b, inps, out, out_std, out_weights, out_bind)

                        if flips != None and rf == -1: inps_b = BatchFlipper(inps_b, flips)
                        inps_b = [xa.to(device, dtype = dtypo) for xa in inps_b]

                        pred_b = model(*inps_b).cpu().detach()

                        metbatches.append([pred_b, out_b, out_std_b, out_weights_b, out_bind_b])
                        if mirror_tracks is not None:
                            mirrored_inps_b = _mirror_inputs(inps_b, mirror_tracks)
                            mirrored_pred_b = model(*mirrored_inps_b).cpu().detach()
                            metbatches.append([
                                mirrored_pred_b, -out_b, out_std_b,
                                out_weights_b, out_bind_b,
                            ])
            

                pred_mbs = np.vstack([mb[0].numpy() for mb in metbatches])
                out_mbs = np.vstack([mb[1].numpy() for mb in metbatches])

                mm_args = copy.deepcopy(metrics_mode[1])


                if metbatches[0][2] is not None: mm_args.update({'std': np.vstack([mb[2].numpy() for mb in metbatches])})
                if metbatches[0][3] is not None: mm_args.update({'weights': np.vstack([mb[3].numpy() for mb in metbatches])})
                if metbatches[0][4] is not None: mm_args.update({'bind': np.vstack([mb[4] for mb in metbatches])})

                metrics[u[1]].append(metrics_mode[0](pred_mbs, out_mbs, **mm_args))


        if e <= 1: best = np.nan_to_num(metrics["Validation"][e])
        model, best, counter, duds, stop = EndEpoch(
            model=model, metrics=metrics, e=e, best=best, counter=counter, smallest=smallest,
            pnMo=pnMo, pnMe=pnMe, pn=pn, patience=patience,
            pred_mbs=pred_mbs, duds=duds, mod_init_mode=mod_init_mode,
            statusprints=statusprints, savebytrain=savebytrain, poors=poors)
        if stop: break
        e += 1
    
    if returnmodel == True: mod = LoadTorch(pnMo)
    if pathname == None: os.remove(pnMo), os.remove(pnMe)
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    
    return (metrics, mod) if returnmodel else metrics

#==========================================================

'''BinWeight (BW) Trainer'''

def EpochUndersampler_BW(bw_train, tspl, bind_train, bin_sizes,
                         EUS_prop, EUS_mode, boost_weights = None, 
                         counter = None, patience = None, replace = False, 
                         tra_out = None):

    '''
    EUS_mode can be either "recip", "comp", "ebs"
    "ebs" mode only supports single value outputs currently. 

    '''

    if EUS_prop == 1 and replace is False: 
        return tspl


    num_sel = int(len(bw_train) * EUS_prop)

    #----------------------------------------------------------------

    if EUS_mode == 'harp': 
        harp_samp = harp.Harpoon_torch(tra_out, select = EUS_prop, repeat=1, num_bins = 500)
        new_tspl = tspl[harp_samp.cpu()]

    #----------------------------------------------------------------

    elif EUS_mode == 'PB': 
        propos = se.GeomNumSpacing(EUS_prop, 1.0, patience - 1, plier = 1)

        propos_cur = propos[counter]

        if propos_cur == 1 and replace is False: 
            return tspl

        num_sel = int(len(bw_train) * propos_cur)

        print(f'DOING {num_sel}')

        new_tspl = np.random.choice(tspl, num_sel, p = bw_train.reshape(-1), replace = replace)

    #----------------------------------------------------------------

    elif EUS_mode == 'opt': 

        opt_samp = bu.OptSample(bind_train, bin_sizes=bin_sizes, select=EUS_prop,
                                n_samples=100, random_state=None)
        
        new_tspl = tspl[opt_samp]
    #----------------------------------------------------------------
        
    elif EUS_mode != 'ebs': 

        if boost_weights is None: boost_weights = 1

        combw_train = bw_train * boost_weights

        combw_train = np.prod(combw_train, axis=1, keepdims=True)

        combw_train = combw_train / np.sum(combw_train)

        new_tspl = np.random.choice(tspl, num_sel, p = combw_train.reshape(-1), replace = replace)
    
    else: 
        pass #Not supporting ebs anymore. 
        
    return new_tspl


def BatchMaker_BW(x, batchsize, make_full=False):
    """
    Efficiently splits a shuffled index array of length x into batches of size batchsize.
    If x is not divisible by batchsize:
      - if make_full is True, fills the last batch with random indices.
      - if make_full is False, the last batch will be smaller.
    Returns a list of numpy arrays (batches of indices).
    """
    idx = np.arange(x)
    np.random.shuffle(idx)
    n_full = x // batchsize
    n_rem = x % batchsize

    batches = [idx[i*batchsize:(i+1)*batchsize] for i in range(n_full)]
    if n_rem > 0:
        if make_full:
            fill = np.random.choice(idx, batchsize - n_rem, replace=True)
            last_batch = np.concatenate((idx[n_full*batchsize:], fill))
            batches.append(last_batch)
        else:
            batches.append(idx[n_full*batchsize:])
    return batches

def BatchMaker_BW_Torch(x, batchsize, make_full=False, fill=None, in_order=False, device=device):
    """
    Efficiently splits an index tensor of length x into batches of size batchsize.

    If x is not divisible by batchsize:
      - if fill/make_full is True, fills the last batch with random indices.
      - if fill/make_full is False, the last batch will be smaller.
    
    If in_order is True, indices are not shuffled and batches are returned in order.
    
    Returns a list of torch tensors (batches of indices) on the specified device.
    """
    if fill is None:
        fill = make_full

    if in_order:
        idx = torch.arange(x, device=device)
    else:
        idx = torch.randperm(x, device=device)

    n_full = x // batchsize
    n_rem = x % batchsize

    batches = [idx[i*batchsize:(i+1)*batchsize] for i in range(n_full)]
    if n_rem > 0:
        if fill:
            fill_idx = idx[torch.randint(0, x, (batchsize - n_rem,), device=device)]
            last_batch = torch.cat((idx[n_full*batchsize:], fill_idx))
            batches.append(last_batch)
        else:
            batches.append(idx[n_full*batchsize:])
    return batches

def BatchData_BW(batchidx, inps, out, out_std, out_weights): 
        
        inps_b = [_take_examples(inp, batchidx) for inp in inps]
        outers = []
        for outx in [out, out_std, out_weights]: 
            if outx is not None: outers.append(_take_examples(outx, batchidx))
            else: outers.append(None)
            
        return inps_b, *outers

def TridentTrainer_BW(
    
    model, 

    inps, out, out_std = None,
    out_bind = None, bin_sizes = None, bw_mode = 'recip',

    Split = None, flips = None, 

    EUS_prop = None, EUS_mode = 'recip', EUS_replace = False, boost = False,
    OEN_train = None, OEN_eval = None,

    mod_init_mode = None, duds = 0, poors = None,

    loss_mode = trident_loss_mode_default(),
    metrics_mode = None, smallest = None, trainmetrics = False,
    batchsize = 128, batchsize_infer = None, opt = Adam, learningrate = 0.001, maxepochs = 20, patience = 5, 
    pathname = None, statusprints = True, returnmodel = False, pickup = False,
    savebytrain = False, seed = None, dtypo = torch.float, mirror = False
    ):

    seed_used = _set_trident_seed(seed)
    shape_warning_emitted = False

    '''
    Started: 2025-12-15
    
    This version weighs the observations by bin weights per epoch and applies the weights to metrics that use the weights. 
    mirror=True negates every input track; a list selects input track indices.
    Mirrored examples also negate all output tracks and are shuffled into training batches.
    No more loss_bind since we are doing weighting instead of local error based metrics. 
    
    Epoch Sampling is either by using weights or Harpoon 

    OEN = One every N. Randomly chooses 1 every N values in the sorted split 
  
    '''

    if batchsize_infer is None: batchsize_infer = batchsize
    
    if statusprints == True: statusprints = 1
    if statusprints == False: statusprints = None

    collectpredictions = False

    #-------------------------------------------
    if isinstance(inps, list) is False: inps = [inps]
    mirror_tracks = _normalize_mirror(mirror, inps)

    if metrics_mode == None: metrics_mode = loss_mode
    if smallest == None: smallest = se.metrics_smallest[metrics_mode[0]]
    
    if duds is None: duds = 0
    metrics = {'Train': [], 'Validation': [], 'duds': int(duds)}
    counter = 0
    e = 0
    #-------------------------------------------
    
    pn = pathname
    if pathname == None: 
        pn = 'Temp_TB_' + str(np.random.randint(100000, 999999))
        pickup = False
    
    pnMo, pnMe = pn + '_Mod.pt', pn + '_Met.p'

    if pickup and os.path.isfile(pnMe):
        try:
            metrics = pickle.load(open(pnMe, 'rb'))
            duds = int(metrics.get('duds', duds))
            metrics['duds'] = duds
            model = LoadTorch(pnMo)
            f = np.nanargmin if smallest else np.nanargmax
            bestat = f(metrics['Validation'])
            counter = len(metrics['Validation']) - bestat - 1
            best = metrics['Validation'][bestat]
            e = len(metrics['Validation']) - 1
        except Exception as ex:
            print(f"failed at : {pnMe}")
            metrics = {'Train': [], 'Validation': [], 'duds': int(duds)}
            counter = 0
            e = 0
            best = np.inf if smallest else -np.inf
            if mod_init_mode is not None:
                print('Reinitializing model due to failed load.')
                model = mod_init_mode[0](model, **mod_init_mode[1])
        
        if metrics.get('terminated', False):
            print('Was previously terminated')
            return (metrics, model) if returnmodel else metrics

    #-------------------------------------------
    
    torch.set_printoptions(precision=6)
    
    model = model.to(device)
    optimizer = opt(model.parameters(), lr = learningrate)

    if trainmetrics != True: collectpredictions = False
    
    if torch.is_tensor(inps[0]) == False: 

        inps = [torch.from_numpy(d).to(device,  dtype = dtypo) for d in inps]
        out = torch.from_numpy(out).to(device,  dtype = dtypo)
        if out_std is not None: out_std = torch.from_numpy(out_std).to(device,  dtype = dtypo)

    #-------------------------------------------

    if isinstance(flips, list) and len(flips) < len(inps):  
        if len(flips) < len(inps): 
            flips = flips + [None] * (len(inps) - len(flips))


    epo_v = 2 if flips != None else 1  

    unique_bins = [np.unique(out_bind[:, g]) for g in np.arange(out_bind.shape[1])]

    boost_weights = None


    bw_base = {x: bu.BinWeights(out_bind[y], bin_sizes = bin_sizes, mode = bw_mode)
               for x, y in zip(['Train', 'Validation'], [Split[0], Split[1]])}
    
    batchidx_base = {x: BatchMaker_BW_Torch(len(out[y]), batchsize = batchsize_infer, 
                                            make_full=False, in_order = True)
                     for x, y in zip(['Train', 'Validation'], [Split[0], Split[1]])}


    while counter < patience - 1 and e < maxepochs - 1: 

        tspl = Split[0]
        bw_train = bw_base['Train']
        tra_bind = out_bind[tspl]
        tra_out = out[tspl]

        if OEN_train is not None: 
            tspl = se.sample_chunks(tspl, chunk_size = OEN_train)
            if EUS_prop is not None: 
                tra_bind = out_bind[tspl]
                bw_train = bu.BinWeights(tra_bind, bin_sizes = bin_sizes, mode = bw_mode)     

        if EUS_prop is not None:
            
            tspl = EpochUndersampler_BW(bw_train, tspl, tra_bind, bin_sizes,
                                        EUS_prop, EUS_mode, boost_weights = boost_weights, 
                                        counter = counter, patience = patience, 
                                        replace = EUS_replace, tra_out = tra_out)
        
        #-------------------------------------------
        tra_bind = out_bind[tspl] 
        tra_wei = bu.BinWeights(tra_bind, bin_sizes = bin_sizes, mode = bw_mode)
        tra_wei = torch.from_numpy(tra_wei).to(device,  dtype = dtypo)
        #-------------------------------------------
        tspl = torch.as_tensor(tspl, device=device)
        tra_out = out[tspl]
        tra_std = out_std[tspl] if out_std is not None else None
        tra_inp = [x[tspl] for x in inps]
        #-------------------------------------------

        if flips is not None: 
            tra_out, tra_wei = [torch.vstack([x, x]) for x in [tra_out, tra_wei]]
            if tra_std is not None: tra_std = torch.vstack([tra_std, tra_std])
            tra_inp = [torch.vstack([x, torch.flip(x, dims = F)]) for x, F in zip(tra_inp, flips)]

        if mirror_tracks is not None:
            mirrored_inps = _mirror_inputs(tra_inp, mirror_tracks)
            tra_inp = [
                _concat_examples(original, mirrored)
                for original, mirrored in zip(tra_inp, mirrored_inps)
            ]
            tra_out = _concat_examples(tra_out, -tra_out)
            tra_wei = _concat_examples(tra_wei, tra_wei)
            tra_std = _concat_examples(tra_std, tra_std)
        
        tidx = BatchMaker_BW_Torch(len(tra_out), batchsize = batchsize, make_full=True, in_order = False)

        used = []

        model.train()

        for ib, b, in enumerate(tidx):

            tra_inp_b, tra_out_b, tra_std_b, tra_wei_b = BatchData_BW(b, tra_inp, tra_out, tra_std, tra_wei)            

            lm_args = copy.deepcopy(loss_mode[1])
            if tra_wei_b is not None: lm_args.update({'weights': tra_wei_b})
            if tra_std_b is not None: lm_args.update({'std': tra_std_b})

            #-------------------------------------------

            optimizer.zero_grad()

            pred_b = model(*tra_inp_b)

            loss = loss_mode[0](pred_b, tra_out_b, **lm_args)
            loss.backward()
            optimizer.step()
            
            if not shape_warning_emitted and pred_b.shape != tra_out_b.shape:
                print(f'WARNING: SHAPES DONT MATCH! Actual {tra_out_b.shape}, Pred {pred_b.shape}')
                shape_warning_emitted = True

            #-------------------------------------------

            if boost: 
                yex = [x for x in [tra_out_b, pred_b.detach()]]
                if out_std is not None: yex.extend(tra_std_b)
                used.append(yex)
        
        if boost: 
            used_outs, used_preds = [torch.cat([x[y] for x in used], dim = 0).cpu().numpy() for y in [0, 1]]
            if out_std is not None: used_std = torch.cat([x[2] for x in used], dim = 0).cpu().numpy()
            else: used_std = None
            used_idx = torch.hstack(tidx).cpu().numpy()
            used_bind = tra_bind[used_idx]

            boost_weights = LossWeights_Collect(used_outs, used_preds, used_std, used_bind, 
                                                out_bind[Split[0]],                             # NEED TO DO THIS
                                                metrics_mode, unique_bins)

        if trainmetrics == False: metrics['Train'].append(np.nan)

        with torch.no_grad():
            model.eval()
            
            q = [['Train', Split[0]], ['Validation', Split[1]]]
            a = 0 if trainmetrics and collectpredictions != True else 1
            
            for iu, u in enumerate(q[a:]): 

                ev_spl = u[1]
                ev_wei = bw_base[u[0]]
                ev_idx = batchidx_base[u[0]]
                if OEN_eval is not None: 
                    ev_spl = se.sample_chunks(ev_spl, chunk_size = OEN_eval)
                    ev_bind = out_bind[ev_spl]
                    ev_wei = bu.BinWeights(ev_bind, bin_sizes = bin_sizes, mode = bw_mode)
                    ev_idx = BatchMaker_BW_Torch(len(ev_spl), batchsize = batchsize_infer, 
                                                 make_full=False, in_order = True)

                ev_spl = torch.as_tensor(ev_spl, device=device)
                ev_wei = torch.from_numpy(ev_wei).to(device,  dtype = dtypo)

                ev_out = out[ev_spl]
                ev_std = out_std[ev_spl] if out_std is not None else None
                ev_inp = [x[ev_spl] for x in inps]
                

                metbatches = []

                for yt in range(epo_v):

                    if yt == 1: ev_inp = [torch.flip(x, dims = F) for x, F in zip(ev_inp, flips)]

                    for ib, b in enumerate(ev_idx): 

                        ev_inp_b, ev_out_b, ev_std_b, ev_wei_b = BatchData_BW(b, ev_inp, ev_out, ev_std, ev_wei)            

                        pred_b = model(*ev_inp_b)

                        metbatches.append([pred_b, ev_out_b, ev_std_b, ev_wei_b])
                        if mirror_tracks is not None:
                            mirrored_inps_b = _mirror_inputs(ev_inp_b, mirror_tracks)
                            mirrored_pred_b = model(*mirrored_inps_b)
                            metbatches.append([
                                mirrored_pred_b, -ev_out_b, ev_std_b, ev_wei_b,
                            ])

                pred_mbs = torch.cat([mb[0] for mb in metbatches], dim = 0)
                out_mbs = torch.cat([mb[1] for mb in metbatches], dim = 0)

                mm_args = copy.deepcopy(metrics_mode[1])
                if ev_std is not None: 
                    std_mbs = torch.cat([mb[2] for mb in metbatches], dim = 0)
                    mm_args.update({'std': std_mbs})
                
                if ev_wei is not None: 
                    wei_mbs = torch.cat([mb[3] for mb in metbatches], dim = 0)
                    mm_args.update({'weights': wei_mbs})                

                metrics[u[0]].append(metrics_mode[0](pred_mbs, out_mbs, **mm_args).cpu().item())
        
        #-------------------------------------------
        if e <= 1: best = np.nan_to_num(metrics["Validation"][e])
        model, best, counter, duds, stop = EndEpoch(
            model=model, metrics=metrics, e=e, best=best, counter=counter, smallest=smallest,
            pnMo=pnMo, pnMe=pnMe, pn=pn, patience=patience,
            pred_mbs=pred_mbs, duds=duds, mod_init_mode=mod_init_mode,
            statusprints=statusprints, savebytrain=savebytrain, poors=poors)
        if stop: break
        e += 1
    
    if returnmodel == True: mod = LoadTorch(pnMo)
    if pathname == None: os.remove(pnMo), os.remove(pnMe)
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    
    return (metrics, mod) if returnmodel else metrics


def _sample_one_per_grouped_chunk(indices, groups, times, chunk_size):
    """Choose one time-ordered index from each chunk within each group."""
    indices = np.asarray(indices)
    groups = np.asarray(groups)
    times = np.asarray(times)

    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Split indices must be a one-dimensional integer array.")
    if groups.ndim != 1 or times.ndim != 1 or groups.size != times.size:
        raise ValueError("Groups and times must be one-dimensional arrays of equal length.")
    if isinstance(chunk_size, (bool, np.bool_)) or not isinstance(
        chunk_size, (int, np.integer)
    ) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    if indices.size == 0:
        return indices.copy()
    if np.any(indices < 0) or np.any(indices >= groups.size):
        raise IndexError("Split indices fall outside the group/time arrays.")

    selected_times = times[indices]
    if np.issubdtype(times.dtype, np.datetime64) and np.isnat(selected_times).any():
        raise ValueError("Sample times must not contain NaT.")
    if np.issubdtype(times.dtype, np.number) and not np.isfinite(selected_times).all():
        raise ValueError("Sample times must be finite.")

    _, group_ids = np.unique(groups[indices], return_inverse=True)
    selected = []
    for group_id in range(group_ids.max() + 1):
        group_indices = indices[group_ids == group_id]
        group_indices = group_indices[
            np.argsort(times[group_indices], kind="stable")
        ]
        for start in range(0, group_indices.size, chunk_size):
            chunk = group_indices[start:start + chunk_size]
            selected.append(np.random.choice(chunk))

    return np.asarray(selected, dtype=indices.dtype)


def TridentTrainer_X(
    
    model, 

    inps, out, out_std = None, out_weights = None,
    out_bind = None, bin_sizes = None, bw_mode = 'recip', 

    Split = None, flips = None, 

    EUS_prop = None, EUS_mode = 'recip', EUS_replace = False, boost = False,
    OEN_train = None, OEN_eval = None, OEN_groups = None, OEN_times = None,

    mod_init_mode = None, duds = 0, poors = None,

    loss_mode = trident_loss_mode_default(),
    metrics_mode = None, smallest = None, trainmetrics = False,
    batchsize = 128, batchsize_infer = None, opt = Adam, learningrate = 0.001, maxepochs = 20, patience = 5, 
    pathname = None, statusprints = True, returnmodel = False, pickup = False,
    savebytrain = False, seed = None, dtypo = torch.float, mirror = False
    ):

    '''
    Bin-aware trainer with optional per-group, time-ordered one-in-N sampling.
    For time series, OEN groups observations by symbol, orders each symbol's
    windows by OEN_times, divides them into consecutive chunks of N windows,
    and randomly selects one window per chunk. Thus OEN_train=5 trains on
    about one fifth of each symbol's windows per epoch, with independently
    chosen windows per symbol. Training selections are redrawn each epoch; a
    partial final chunk contributes one window. OEN_eval selects once and
    reuses its sample for consistent metrics. OEN_groups and OEN_times must
    align with the full observation arrays. Mirroring negates selected input
    tracks and targets while preserving the original bin bindings.
    '''

    seed_used = _set_trident_seed(seed)
    shape_warning_emitted = False

    if batchsize_infer is None: batchsize_infer = batchsize

    if (OEN_groups is None) != (OEN_times is None):
        raise ValueError("OEN_groups and OEN_times must be provided together.")
    if OEN_groups is not None:
        OEN_groups = np.asarray(OEN_groups)
        OEN_times = np.asarray(OEN_times)
        if (
            OEN_groups.ndim != 1
            or OEN_times.ndim != 1
            or OEN_groups.size != len(out)
            or OEN_times.size != len(out)
        ):
            raise ValueError(
                "OEN_groups and OEN_times must be one-dimensional and align with out."
            )
    if (OEN_train is not None or OEN_eval is not None) and OEN_groups is None:
        raise ValueError(
            "Per-group OEN sampling requires OEN_groups and OEN_times."
        )
    if out_weights is not None and len(out_weights) != len(out):
        raise ValueError("out_weights must align with the observations in out.")
    if out_bind is None and out_weights is None:
        raise ValueError("Provide either out_bind or explicit out_weights.")
    if (EUS_prop is not None or boost) and out_bind is None:
        raise ValueError("EUS_prop and boost require out_bind.")

    if statusprints == True: statusprints = 1
    if statusprints == False: statusprints = None

    collectpredictions = False

    #-------------------------------------------
    if isinstance(inps, list) is False: inps = [inps]
    mirror_tracks = _normalize_mirror(mirror, inps)

    if metrics_mode == None: metrics_mode = loss_mode
    if smallest == None: smallest = se.metrics_smallest[metrics_mode[0]]
    
    if duds is None: duds = 0
    metrics = {'Train': [], 'Validation': [], 'duds': int(duds)}
    counter = 0
    e = 0
    #-------------------------------------------
    
    pn = pathname
    if pathname == None: 
        pn = 'Temp_TB_' + str(np.random.randint(100000, 999999))
        pickup = False
    
    pnMo, pnMe = pn + '_Mod.pt', pn + '_Met.p'

    if pickup and os.path.isfile(pnMe):
        try:
            metrics = pickle.load(open(pnMe, 'rb'))
            duds = int(metrics.get('duds', duds))
            metrics['duds'] = duds
            model = LoadTorch(pnMo)
            f = np.nanargmin if smallest else np.nanargmax
            bestat = f(metrics['Validation'])
            counter = len(metrics['Validation']) - bestat - 1
            best = metrics['Validation'][bestat]
            e = len(metrics['Validation']) - 1
        except Exception as ex:
            print(f"failed at : {pnMe}")
            metrics = {'Train': [], 'Validation': [], 'duds': int(duds)}
            counter = 0
            e = 0
            best = np.inf if smallest else -np.inf
            if mod_init_mode is not None:
                print('Reinitializing model due to failed load.')
                model = mod_init_mode[0](model, **mod_init_mode[1])
        
        if metrics.get('terminated', False):
            print('Was previously terminated')
            return (metrics, model) if returnmodel else metrics

    #-------------------------------------------
    
    torch.set_printoptions(precision=6)
    
    model = model.to(device)
    optimizer = opt(model.parameters(), lr = learningrate)

    if trainmetrics != True: collectpredictions = False
    
    if torch.is_tensor(inps[0]) == False: 

        inps = [torch.from_numpy(d).to(device,  dtype = dtypo) for d in inps]
        out = torch.from_numpy(out).to(device,  dtype = dtypo)
        if out_std is not None: out_std = torch.from_numpy(out_std).to(device,  dtype = dtypo)
    if out_weights is not None:
        out_weights = torch.as_tensor(out_weights, device=device, dtype=dtypo)

    #-------------------------------------------

    if isinstance(flips, list) and len(flips) < len(inps):  
        if len(flips) < len(inps): 
            flips = flips + [None] * (len(inps) - len(flips))


    epo_v = 2 if flips != None else 1  

    unique_bins = (
        [np.unique(out_bind[:, g]) for g in np.arange(out_bind.shape[1])]
        if out_bind is not None else None
    )

    boost_weights = None


    bw_base = (
        {x: bu.BinWeights(out_bind[y], bin_sizes = bin_sizes, mode = bw_mode)
         for x, y in zip(['Train', 'Validation'], [Split[0], Split[1]])}
        if out_bind is not None else None
    )
    
    batchidx_base = {x: BatchMaker_BW_Torch(len(out[y]), batchsize = batchsize_infer, 
                                            make_full=False, in_order = True)
                     for x, y in zip(['Train', 'Validation'], [Split[0], Split[1]])}

    if OEN_eval is not None:
        eval_splits = {
            x: _sample_one_per_grouped_chunk(y, OEN_groups, OEN_times, OEN_eval)
            for x, y in zip(['Train', 'Validation'], [Split[0], Split[1]])
        }
    else:
        eval_splits = None

    while counter < patience - 1 and e < maxepochs - 1: 

        tspl = Split[0]
        bw_train = bw_base['Train'] if bw_base is not None else None
        tra_bind = out_bind[tspl] if out_bind is not None else None
        tra_out = out[tspl]

        if OEN_train is not None: 
            tspl = _sample_one_per_grouped_chunk(
                tspl, OEN_groups, OEN_times, OEN_train
            )
            tra_out = out[tspl]
            if EUS_prop is not None: 
                tra_bind = out_bind[tspl]
                bw_train = bu.BinWeights(tra_bind, bin_sizes = bin_sizes, mode = bw_mode)     

        if EUS_prop is not None:
            
            tspl = EpochUndersampler_BW(bw_train, tspl, tra_bind, bin_sizes,
                                        EUS_prop, EUS_mode, boost_weights = boost_weights, 
                                        counter = counter, patience = patience, 
                                        replace = EUS_replace, tra_out = tra_out)
        
        #-------------------------------------------
        tra_bind = out_bind[tspl] if out_bind is not None else None
        if out_weights is None:
            tra_wei = bu.BinWeights(tra_bind, bin_sizes = bin_sizes, mode = bw_mode)
            tra_wei = torch.from_numpy(tra_wei).to(device, dtype=dtypo)
        else:
            tra_wei = out_weights[torch.as_tensor(tspl, device=device)]
        #-------------------------------------------
        tspl = torch.as_tensor(tspl, device=device)
        tra_out = out[tspl]
        tra_std = out_std[tspl] if out_std is not None else None
        tra_inp = [x[tspl] for x in inps]
        #-------------------------------------------

        if flips is not None: 
            tra_out, tra_wei = [torch.vstack([x, x]) for x in [tra_out, tra_wei]]
            if tra_std is not None: tra_std = torch.vstack([tra_std, tra_std])
            tra_inp = [torch.vstack([x, torch.flip(x, dims = F)]) for x, F in zip(tra_inp, flips)]
            if tra_bind is not None:
                tra_bind = np.concatenate((tra_bind, tra_bind), axis=0)

        if mirror_tracks is not None:
            mirrored_tra_inp = _mirror_inputs(tra_inp, mirror_tracks)
            tra_inp = [
                torch.cat((original, mirrored), dim=0)
                for original, mirrored in zip(tra_inp, mirrored_tra_inp)
            ]
            tra_out = torch.cat((tra_out, -tra_out), dim=0)
            if tra_std is not None:
                tra_std = torch.cat((tra_std, tra_std), dim=0)
            if tra_bind is not None:
                tra_bind = np.concatenate((tra_bind, tra_bind), axis=0)
            if out_weights is None and tra_bind is not None:
                tra_wei = torch.from_numpy(
                    bu.BinWeights(tra_bind, bin_sizes=bin_sizes, mode=bw_mode)
                ).to(device, dtype=dtypo)
            elif tra_wei is not None:
                tra_wei = torch.cat((tra_wei, tra_wei), dim=0)
        
        tidx = BatchMaker_BW_Torch(len(tra_out), batchsize = batchsize, make_full=True, in_order = False)

        used = []

        model.train()

        for ib, b, in enumerate(tidx):

            tra_inp_b, tra_out_b, tra_std_b, tra_wei_b = BatchData_BW(b, tra_inp, tra_out, tra_std, tra_wei)            

            lm_args = copy.deepcopy(loss_mode[1])
            if tra_wei_b is not None: lm_args.update({'weights': tra_wei_b})
            if tra_std_b is not None: lm_args.update({'std': tra_std_b})

            #-------------------------------------------

            optimizer.zero_grad()

            pred_b = model(*tra_inp_b)

            loss = loss_mode[0](pred_b, tra_out_b, **lm_args)
            loss.backward()
            optimizer.step()
            
            if not shape_warning_emitted and pred_b.shape != tra_out_b.shape:
                print(f'WARNING: SHAPES DONT MATCH! Actual {tra_out_b.shape}, Pred {pred_b.shape}')
                shape_warning_emitted = True

            #-------------------------------------------

            if boost: 
                yex = [x for x in [tra_out_b, pred_b.detach()]]
                if out_std is not None: yex.extend(tra_std_b)
                used.append(yex)
        
        if boost: 
            used_outs, used_preds = [torch.cat([x[y] for x in used], dim = 0).cpu().numpy() for y in [0, 1]]
            if out_std is not None: used_std = torch.cat([x[2] for x in used], dim = 0).cpu().numpy()
            else: used_std = None
            used_idx = torch.hstack(tidx).cpu().numpy()
            used_bind = tra_bind[used_idx]

            boost_weights = LossWeights_Collect(used_outs, used_preds, used_std, used_bind, 
                                                out_bind[Split[0]],                             # NEED TO DO THIS
                                                metrics_mode, unique_bins)

        if trainmetrics == False: metrics['Train'].append(np.nan)

        with torch.no_grad():
            model.eval()
            
            q = [['Train', Split[0]], ['Validation', Split[1]]]
            a = 0 if trainmetrics and collectpredictions != True else 1
            
            for iu, u in enumerate(q[a:]): 

                ev_spl = u[1] if eval_splits is None else eval_splits[u[0]]
                ev_wei = (
                    bw_base[u[0]] if out_weights is None else
                    out_weights[torch.as_tensor(ev_spl, device=device)]
                )
                ev_idx = batchidx_base[u[0]]
                if OEN_eval is not None: 
                    if out_weights is None:
                        ev_bind = out_bind[ev_spl]
                        ev_wei = bu.BinWeights(ev_bind, bin_sizes = bin_sizes, mode = bw_mode)
                    ev_idx = BatchMaker_BW_Torch(len(ev_spl), batchsize = batchsize_infer, 
                                                 make_full=False, in_order = True)

                ev_spl = torch.as_tensor(ev_spl, device=device)
                ev_wei = torch.as_tensor(ev_wei, device=device, dtype=dtypo)

                ev_out = out[ev_spl]
                ev_std = out_std[ev_spl] if out_std is not None else None
                ev_inp = [x[ev_spl] for x in inps]
                

                metbatches = []

                for yt in range(epo_v):

                    if yt == 1: ev_inp = [torch.flip(x, dims = F) for x, F in zip(ev_inp, flips)]

                    for ib, b in enumerate(ev_idx): 

                        ev_inp_b, ev_out_b, ev_std_b, ev_wei_b = BatchData_BW(b, ev_inp, ev_out, ev_std, ev_wei)            
                        pred_b = model(*ev_inp_b)

                        metbatches.append([pred_b, ev_out_b, ev_std_b, ev_wei_b])
                        if mirror_tracks is not None:
                            mirrored_ev_inp_b = _mirror_inputs(ev_inp_b, mirror_tracks)
                            mirrored_pred_b = model(*mirrored_ev_inp_b)
                            metbatches.append([
                                mirrored_pred_b,
                                -ev_out_b,
                                ev_std_b,
                                ev_wei_b,
                            ])

                pred_mbs = torch.cat([mb[0] for mb in metbatches], dim = 0)
                out_mbs = torch.cat([mb[1] for mb in metbatches], dim = 0)

                mm_args = copy.deepcopy(metrics_mode[1])
                if ev_std is not None: 
                    std_mbs = torch.cat([mb[2] for mb in metbatches], dim = 0)
                    mm_args.update({'std': std_mbs})
                
                if ev_wei is not None: 
                    wei_mbs = torch.cat([mb[3] for mb in metbatches], dim = 0)
                    mm_args.update({'weights': wei_mbs})                

                metrics[u[0]].append(metrics_mode[0](pred_mbs, out_mbs, **mm_args).cpu().item())
        
        #-------------------------------------------
        if e <= 1: best = np.nan_to_num(metrics["Validation"][e])
        model, best, counter, duds, stop = EndEpoch(
            model=model, metrics=metrics, e=e, best=best, counter=counter, smallest=smallest,
            pnMo=pnMo, pnMe=pnMe, pn=pn, patience=patience,
            pred_mbs=pred_mbs, duds=duds, mod_init_mode=mod_init_mode,
            statusprints=statusprints, savebytrain=savebytrain, poors=poors)
        if stop: break
        e += 1
    
    if returnmodel == True: mod = LoadTorch(pnMo)
    if pathname == None: os.remove(pnMo), os.remove(pnMe)
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    
    return (metrics, mod) if returnmodel else metrics


#===========================================================

''' Functions for boosting '''

def LossWeights(model, tspl, 
                inps, out, out_std, 
                out_bind, metrics_mode, flips, batchsize, per_bin = 20, 
                dtypo = torch.float): 

    '''
    computes per bin loss and determines weights from it
    returns tra_bind shape. 
    '''

    tra_bind = out_bind[tspl] 
    groups = tra_bind.shape[1]

    # Precompute unique bins for each group only once
    unique_bins = [np.unique(out_bind[:, g].reshape(-1)) for g in range(groups)]

    samps = []
    samp_dict = {}
    start = 0

    # Vectorized sampling per bin
    for g in range(groups):
        tra_bind_g = tra_bind[:, g].reshape(-1)
        samp_dict[g] = {}
        for u in unique_bins[g]:
            idx = np.where(tra_bind_g == u)[0]
            n = len(idx)
            if n == 0:
                continue
            if n < per_bin:
                choose = tspl[idx]
            else:
                choose = np.random.choice(tspl[idx], size=per_bin, replace=False)
            samps.extend(choose)
            samp_dict[g][u] = np.arange(len(choose)) + start
            start += len(choose)

    samps = np.hstack(samps)

    mini_out, mini_bind = [x[samps] for x in [out, out_bind]]
    mini_std = out_std[samps] if out_std is not None else None
    mini_inp = [x[samps] for x in inps]

    if flips is not None: 
        mini_out = torch.vstack([mini_out, mini_out])
        if mini_std is not None: mini_std = torch.vstack([mini_std, mini_std])
        mini_inp = [torch.vstack([x, torch.flip(x, dims = F)]) for x, F in zip(mini_inp, flips)]
    
    midx = BatchMaker_BW(len(mini_out), batchsize = batchsize, make_full = False) 

    preds = []

    with torch.no_grad():
        model.eval()

        for ib, b, in enumerate(midx):

                mini_inp_b, mini_out_b, mini_std_b, _ = BatchData_BW(b, mini_inp, mini_out, mini_std, out_weights = None)            
                
                mini_inp_b = [xa.to(device, dtype = dtypo) for xa in mini_inp_b]

                pred_b = model(*mini_inp_b).cpu().detach().numpy()

                preds.append(pred_b)
    
    preds = np.concatenate(preds, axis = 0)

    lossweights = np.ones(tra_bind.shape)

    for g in np.arange(groups): 
        
        scores = []
        
        for k, v in samp_dict[g].items(): 
            
            mini_out_k, preds_k = [x[v][:, g] for x in [mini_out, preds]]  
            
            mm_args = copy.deepcopy(metrics_mode[1])
            
            if out_std is not None: 
                mini_std_b = mini_std[v][:, g].numpy()
                mm_args.update({'std': mini_std_b})
            
            score = metrics_mode[0](preds_k, mini_out_k.numpy(), **mm_args)

            scores.append(score)
        
        scores = np.array(scores)           # SCORES ARE POSITIVE AND LOWER IS BETTER

        scores_best = scores.min()

        scores_weights = scores / scores_best
        scores_weights = scores_weights / np.sum(scores_weights)

        # Scale to [1, 10]
        min_w, max_w = scores_weights.min(), scores_weights.max()
        if max_w > min_w:
            scores_weights = 1 + 9 * (scores_weights - min_w) / (max_w - min_w)
        else:
            scores_weights = np.ones_like(scores_weights)

        for k in samp_dict[g].keys(): 

            filt = tra_bind[:, g].reshape(-1) == k

            lossweights[filt, g, :, :] = scores_weights[k]

    
    return lossweights


def LossWeights_Collect(
        used_outs, used_preds, used_std, used_bind, 
        tra_bind,
        metrics_mode, unique_bins): 
    '''
    computes per bin loss and determines weights from it
    returns tra_bind shape. 
    '''
    groups = used_bind.shape[1]
    lossweights = np.ones(tra_bind.shape)

    for g in np.arange(groups): 
        uni_bins_g = unique_bins[g]
        scores = np.zeros(len(uni_bins_g))

        for iu, u in enumerate(uni_bins_g): 
            idx_filt = used_bind[:, g] == u
            if np.sum(idx_filt) > 1: 
                mini_out_k, preds_k = [x[idx_filt][:, g] for x in [used_outs, used_preds]]  
                mm_args = copy.deepcopy(metrics_mode[1])
                if used_std is not None: 
                    mini_std_b = used_std[idx_filt][:, g]
                    mm_args.update({'std': mini_std_b})
                score = metrics_mode[0](preds_k, mini_out_k, **mm_args)
            else: 
                score = 0
            scores[iu] = score

        scores_worst = scores.max()
        scores[scores == 0] = scores_worst
        scores_best  = scores.min()

        scores_weights = scores / scores_best
        scores_weights = scores_weights / np.sum(scores_weights)

        # Scale to [1, 10]
        min_w, max_w = scores_weights.min(), scores_weights.max()
        if max_w > min_w:
            scores_weights = 1 + 9 * (scores_weights - min_w) / (max_w - min_w)
        else:
            scores_weights = np.ones_like(scores_weights)

        for iu, u in enumerate(uni_bins_g): 
            filt = tra_bind[:, g].reshape(-1) == u
            if lossweights.ndim == 2:
                lossweights[filt, g] = scores_weights[iu]
            elif lossweights.ndim == 4:
                lossweights[filt, g, :, :] = scores_weights[iu]
            else:
                raise ValueError("tra_bind (and thus lossweights) must be 2D or 4D.")

    return lossweights


#===========================================================
'''Scorers and Repeaters'''

def FindSmallest_Trident(trainer_args): 
    #trainer_args needs to have always has 'loss_mode' and 'metrics_mode' 
    
    m = 'metrics_mode'
    if 'metrics_mode' not in trainer_args.keys():
        m = 'loss_mode'
    elif trainer_args['metrics_mode'] is None: m = 'loss_mode'
    
    mode = None if m == 'loss_mode' and 'loss_mode' not in trainer_args.keys() else trainer_args[m]
    if mode is None: mode = trident_loss_mode_default
    
    return mode[0]

#------------------------------------------

TCS_args = {'trainer': TridentTrainer, 'trainer_args': {}, 'smallest': None,
            'pathname': None, 'returnmodel': False,
            'get_predictions': True, 'pred_rewrite': False, 'add_pred_args': {}, 
            'metrics_mode': None, 'use_sampleweights': False,
            'score_on': 2}

def TridentCanScorer(algo, algo_args,
                     data = None, Split = None,
                     trainer = TridentTrainer, trainer_args = {}, smallest = None,
                     pathname = None, returnmodel = False,

                     get_predictions = False, pred_rewrite = False, add_pred_args = {}, 
                     metrics_mode = None, use_sampleweights = False,
                     score_predictions = False,
                     score_on = 2, score_only = False): 
    
    
    #Trident Trainers return a dictionary of metrics with the following structure: 
    # metrics: {'Train': [n,n,n,], 'Validation': [n,n,n,n,]}
    #Training hyperparameters: learning rate, optimizer, batchsize 
    
    #metrics_mode removed, needs to be in trainer_args... 

    #25.01.15 modifications: 
        # get_predictions: gets the predictions on all the data. Must have savemodels enabled and a pathname
        # score_on (IF GET_PREDICTIONS): scores the model based on this idx of the split (0 = 1)

    #25.02.03 modifications: 

        # DATA AND SPLIT COULD BE NONE - ALREADY SPECIFIED IN TRAINER ARGS. 
        # Also NO USE SAMPLE WEIGHTS. 

        #If score_only, then ONLY do predicitons for the score_on

    #-------------------------------------------

    if Split is not None: trainer_args['Split'] = Split
    if data is not None: trainer_args['data'] = data

    #-------------------------------------------

    if metrics_mode is None: metrics_mode = trident_loss_mode_default()

    trainer_args_prefix = 'TA_'
    
    algo_args_copy = algo_args.copy()
    traininghp = ['batchsize', 'opt', 'learningrate']
    aak = list(algo_args_copy.keys())

    for a in aak: 
        if a in traininghp: 
            trainer_args[a] = algo_args_copy[a]
            del algo_args_copy[a]
        elif a.startswith(trainer_args_prefix): 
            a2 = a.removeprefix(trainer_args_prefix)
            trainer_args[a2] = algo_args_copy[a]
            del algo_args_copy[a]

    m = algo(**algo_args_copy)
    
    if smallest is None: smallest = FindSmallest_Trident(trainer_args)
            
    trainer_args['pathname'] = pathname
    trainer_args['returnmodel'] = returnmodel

    trainerout = trainer(m, **trainer_args)


    r = np.nanmin if smallest else np.nanmax 
    met = r(trainerout['Validation']) if returnmodel is False else r(trainerout[0]['Validation'])

    if 'metrics_mode' in trainer_args: metrics_mode = trainer_args['metrics_mode']
    elif 'loss_mode' in trainer_args: metrics_mode = trainer_args['loss_mode']


    if get_predictions: 

        inps = trainer_args['inps']

        if 'batchsize' not in list(add_pred_args.keys()): 
            if 'batchsize' in aak: add_pred_args['batchsize'] = trainer_args['batchsize']
            else: add_pred_args['batchsize'] = 128 # DEFAULT

        if 'flips' not in list(add_pred_args.keys()): 
            if 'flips' in trainer_args: add_pred_args['flips'] = trainer_args['flips']

        add_pred_args['rewrite'] = pred_rewrite # TAKES PRECENDENCE

        idx_sel = trainer_args['Split'][score_on]
        
        ext, inps_predo = '', inps
        if score_only: 
            ext = '_only_' + str(score_on)
            inps_predo = [qer[idx_sel] for qer in inps]

        preds = TridentPredMulti(pathname + '_Mod.pt', inps_predo, 
                                 pn_preds = pathname + '_Preds' + ext + '.p', 
                                 **add_pred_args)


        if score_predictions: 

            for keyo in ['out_std', 'out_weights', 'out_bind']: 
                if keyo not in trainer_args.keys(): trainer_args[keyo] = None

            out, out_std, out_weights, out_bind = [trainer_args[x] for x in ['out', 'out_std', 'out_weights', 'out_bind']]
            
            out_sel = out[idx_sel]
            preds_sel = preds if score_only else preds[idx_sel]

            mm_args = copy.deepcopy(metrics_mode[1])
            if out_std is not None: mm_args.update({'std': out_std[idx_sel]})
            if out_bind is not None: mm_args.update({'bind': out_bind[idx_sel]})

            met = metrics_mode[0](preds_sel, out_sel, **mm_args)

    return (met, trainerout[1]) if returnmodel else met

#------------------------------------------

TCR_args = {'Splits': None, 'repeats': 3,
            
            'trainer': TridentTrainer, 'trainer_args': {}, 'smallest': None,
            'get_predictions': True, 'pred_rewrite': False, 'add_pred_args': {}, 
            'metrics_mode': None,
            'score_on': 2, 
            
            'pickup': False, 'statusprints': True, 'pathname': None, 'savemodels': False, 
            'ext': None, 'returnmodel': False} 

def TridentCanRepeater(algo, algo_args, data, Splits = None, 
                       repeats = 3, 
                       
                    #TRIDENTCANSCORER ARGS: 
                       trainer = TridentTrainer, trainer_args = {}, smallest = None,
                       get_predictions = True, pred_rewrite = False, add_pred_args = {}, 
                       metrics_mode = None,
                       score_on = 2, score_only = False, score_predictions = False,

                       pickup = False, statusprints = True, pathname = None, savemodels = False, 
                       ext = None, returnmodel = False):

    #SEPT 20 2023 EDIT: MUST BE DATA + SPLIT FORMAT, NOT PRE-SPLIT GARBO. 

    if smallest is None: smallest = FindSmallest_Trident(trainer_args)

    if ext is True: ext = 'TriCanRep'
    newpathname = se.NewFolder(pathname, ext = ext)

    if Splits is None: Splits = [None]    
    elif isinstance(Splits[0], list) is False: Splits = [Splits]
    lsp = len(Splits)
            
    pnTR_Me = newpathname + 'Mets.p'
    
    modelcombos = []
    newmetrics = {} 
    for s in range(lsp):
        newmetrics[s] = {}
        for r in range(repeats):
            newmetrics[s][r] = None
            modelcombos.append([s, r])

    if pickup and os.path.isfile(pnTR_Me): 
        oldmetrics = se.PickleLoad(pnTR_Me)
        for s in oldmetrics.keys(): 
            for r in oldmetrics[s].keys(): 
                newmetrics[s][r] = oldmetrics[s][r]

    savepath = None

    TCS_args = {'trainer': trainer, 'trainer_args': trainer_args, 
                'smallest': smallest, 'returnmodel': False, 'metrics_mode': metrics_mode,
                'get_predictions': get_predictions, 'pred_rewrite': pred_rewrite, 
                'score_on': score_on, 'score_only': score_only, 'score_predictions': score_predictions,
                'add_pred_args': add_pred_args}
    
    for c in modelcombos: 
        s, r = c
        
        if newmetrics[s][r] is None:
           
            if statusprints == True: print(f' Cross val {s+1} of {lsp}, Repeat {r+1} of {repeats}')

            if newpathname is not None and savemodels == True: savepath = newpathname + str(s) + '_' + str(r)

            newmetrics[s][r] = TridentCanScorer(algo, algo_args, data, Split = Splits[s],
                                                **TCS_args, pathname = savepath)

            if statusprints == True: print(f"Score of {s, r}: {newmetrics[s][r]}")

            if newpathname is not None: pickle.dump(newmetrics, open(pnTR_Me, 'wb'))

    metrics = co.Metrics2Flat({0: se.PickleLoad(pnTR_Me)})

    metrics = np.array([m for m in metrics if m is not None])
    
    f = np.nanargmin if smallest else np.nanargmax
    bm = f(metrics)
    bz = metrics[bm]
    bs, br = modelcombos[bm]
        
    print(f'Best Score {bz} at Cross val {bs+1} of {lsp} and Repeat {br+1} of {repeats}')
    
    if newpathname is not None: 
        bestpath = newpathname + str(bs) + '_' + str(br) + '_Mod.pt'
        print(f'The pathname is: {bestpath}')
    
        if returnmodel: 
            bestmod = LoadTorch(bestpath)
            bestmod = bestmod.eval()
    else: returnmodel = False
    
    return (metrics, bestmod) if returnmodel else metrics






#===========================================================

'''Binned Loss'''

def ByAxis(inp, byaxis = -1, mode = None, pyt = False): 
    #applies a function by axis
    
    origshape = inp.shape
    lenba = origshape[byaxis]

    xp = torch if isinstance(inp, torch.Tensor) else np

    inps = xp.split(inp, lenba, byaxis)

    if mode is not None: inps = [mode[0](np, **mode[1]) for np in inps]

    return inps



def BinnedLoss(inp1, inp2, std = None, 
               
               weights = None, useweights = True, 

                bind = None, bin_sizes = None,
                byaxis = None, seperate = False,

                metrics_mode = [mex.AError, {'expo': 2}],
                summarize_mode = [mex.MeanExpo, {'expo': 2}]):
    

    ''' 
    Added bin_sizes to inform of the sizes of the bins as proportion of the total range.
    Needs to be of shape (inp1.shape[byaxis], num_bins) and must add to 1.
    
    '''

    xp = torch if isinstance(inp1, torch.Tensor) else np
    
    #uni is determined by the input always. 
    
    weio = True if weights is not None and isinstance(weights, int) is False and useweights else False

    inp = [inp1, inp2] if std is None else [inp1, inp2, std]
    if weio: inp = [*inp, weights]

    if bin_sizes is None: bin_sizes = [None] * 10

    if byaxis is not None:
        inp_ba = [ByAxis(p, byaxis = byaxis) 
                  for p in inp] #so now a list of lists, each list having seperated by axis 
        inp_pairs = [[p[i] for p in inp_ba] for i in range(len(inp_ba[0]))]
        bind = ByAxis(bind, byaxis = byaxis) #BY DEFAULT IT IS NUMPY
        
    else: 
        inp_pairs = [inp]
        bind = [bind]
        

    uni =  [np.unique(b) for b in bind]

    gxs = []
    
    for ip, bi, un, bxo in zip(inp_pairs, bind, uni, bin_sizes):

        par = bu.BinParser(bi.reshape(-1), uni = un, categorical = True)

        gx = []

        for a in par: 

            if len(a) == 0: continue 


            weighto = ip[-1][a] if weio else None

            sco = metrics_mode[0](*[b[a] for b in ip[:-1]], weights = weighto, 
                                    **metrics_mode[1])
            
            gx.append(sco)

        
        gx = xp.stack(gx)

        if bxo is not None: 

            bxo = [x for x, a in zip(bxo, par) if len(a) > 0]

            # Ensure bxo matches inp1 type and device
            if torch.is_tensor(inp1):
                bxo = torch.tensor(bxo, dtype=inp1.dtype, device=inp1.device)
            else:
                bxo = np.array(bxo, dtype=inp1.dtype if hasattr(inp1, 'dtype') else None)
            
            gx = gx * bxo
        
        gxs.append(gx)
    
    if summarize_mode is not None: 
    
        if seperate: 
            gx_sums = [summarize_mode[0](gx, **summarize_mode[1]) for gx in gxs]
        else: 
            gxs = xp.stack(gxs)
            gx_sums = summarize_mode[0](gxs, **summarize_mode[1])
    
    else: gx_sums = gxs

    return gx_sums

#-------------------------------------------

def BinnedLoss_Overlap(inp1, inp2, std=None,
                  weights=None, useweights=True,
                  bind=None,
                  byaxis=None, seperate=False,
                  metrics_mode=[mex.AError, {'expo': 2}],
                  summarize_mode=[mex.MeanExpo, {'expo': 2}],
                  pyt=False,indiv_error = False):
    

    ''' bind needs to be of shape (N, maxbins) or if byaxis then an additional dimension there'''

    weio = weights is not None and not isinstance(weights, int) and useweights

    inp = [inp1, inp2] if std is None else [inp1, inp2, std]
    if weio:
        inp = [*inp, weights]

    if byaxis is not None:
        inp_ba = [ByAxis(p, byaxis=byaxis, pyt=pyt) for p in inp]
        inp_pairs = [[p[i] for p in inp_ba] for i in range(len(inp_ba[0]))]
        bind = ByAxis(bind, byaxis=byaxis, pyt=False)
    else:
        inp_pairs = [inp]
        bind = [bind]

    gxs = []

    indiv_errors = []

    for ip, bi in zip(inp_pairs, bind):
    
        par = se.Belong2Window(bi)

        if weio:
            gx = [metrics_mode[0](*[b[a] for b in ip[:-1]], weights = ip[-1][a], 
                                  **metrics_mode[1])
                                  for a in par if len(a) > 1]
        else: 
            gx = [metrics_mode[0](*[b[a] for b in ip], 
                                  **metrics_mode[1])
                                  for a in par if len(a) > 1]
        
        gx = torch.stack(gx) if pyt else np.array(gx)
        
        gxs.append(gx)


        if indiv_error: 
            
            mask1 = np.full(bi.shape, np.nan, dtype=np.float32)
            gx_np = gx.cpu().numpy() if pyt else gx

            # Use unique bins to avoid out-of-bounds and ensure all bins are covered
            unique_bins = np.unique(bi)
            for bix in unique_bins:
                mask1[bi == bix] = gx_np[bix]

            indiv_err = np.nanmean(mask1, axis=1)
            indiv_errors.append(indiv_err)
            
    
    if summarize_mode is not None:
        if seperate:
            gx_sums = [summarize_mode[0](gx, **summarize_mode[1]) for gx in gxs]
        else:
            gxs = torch.stack(gxs) if pyt else np.stack(gxs)
            gx_sums = summarize_mode[0](gxs, **summarize_mode[1])
    else:
        gx_sums = gxs

    if indiv_error:
        return gx_sums, indiv_errors if len(indiv_errors) > 1 else indiv_errors[0]
    else:
        return gx_sums
    



























    #-------------------------------------------

    ''' ATTENTION LAYERS '''

import torch.nn.functional as F

class PerDimAttentionPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.w = nn.Parameter(torch.empty(embed_dim))
        self.reset_parameters()

    def reset_parameters(self):
        # Same initialization style PyTorch uses for Linear weights
        nn.init.kaiming_uniform_(self.w.unsqueeze(0), a=5**0.5)

    def forward(self, x):
        """
        x: (N, E, L, 1)
        returns: (N, E, 1, 1)
        """

        x = x.squeeze(-1)                 # (N, E, L)

        # Attention logits: (N, E, L)
        logits = x * self.w.unsqueeze(-1)

        # Softmax over sequence positions
        weights = F.softmax(logits, dim=-1)

        # Weighted sum over L
        pooled = torch.sum(weights * x, dim=-1)   # (N, E)

        return pooled.unsqueeze(-1).unsqueeze(-1)


class DiagonalAttentionPooling(nn.Module):
    """
    Dimension-wise attention pooling (diagonal mode from Balci et al.)
    Input:  (N, E, L, 1)
    Output: (N, E, 1, 1), (N, E, L)
    """
    def __init__(self, embed_dim, init_constant=2):
        super().__init__()
        self.feature_size = embed_dim

        # One learnable weight per channel (diagonal mode)
        self.weight = nn.Parameter(torch.empty(embed_dim))

        # Initialize to constant * ones (matches Balci implementation)
        with torch.no_grad():
            nn.init.ones_(self.weight)
            self.weight.mul_(init_constant)

        self.softmax = nn.Softmax(dim=-1)

        self.reset_parameters()
    
    def reset_parameters(self):
        # Kaiming uniform initialization (like nn.Linear)
        nn.init.kaiming_uniform_(self.weight.unsqueeze(0), a=5**0.5)


    def forward(self, x):
        """
        x: (N, E, L, 1)
        returns:
            pooled: (N, E, 1, 1)
            mask:   (N, E, L)
        """

        # Remove trailing singleton
        x = x.squeeze(-1)   # (N, E, L)

        # Compute attention logits:
        # mask[b, c, l] = x[b, c, l] * weight[c]
        mask = torch.einsum("bcl, c -> bcl", x, self.weight)

        # Softmax over sequence length
        mask = self.softmax(mask)   # (N, E, L)

        # Weighted sum across L
        pooled = torch.sum(x * mask, dim=-1)   # (N, E)

        # Restore shape
        pooled = pooled.unsqueeze(-1).unsqueeze(-1)

        return pooled


class RegularAttentionPooling(nn.Module):
    """
    Standard attention pooling:
        scores_i = q^T x_i
        weights = softmax(scores)
        h = sum_i weights_i * x_i
    """

    def __init__(self, embed_dim):
        super().__init__()
        # Learned query vector q ∈ R^E
        self.q = nn.Parameter(torch.empty(embed_dim))
        self.reset_parameters()

    def reset_parameters(self):
        # Kaiming uniform initialization (like nn.Linear)
        nn.init.kaiming_uniform_(self.q.unsqueeze(0), a=5**0.5)

    def forward(self, x):
        """
        x: (N, E, L, 1)
        returns: (N, E, 1, 1)
        """

        # Remove trailing singleton
        x = x.squeeze(-1)          # (N, E, L)

        # Move sequence dimension forward for dot-product
        x_seq = x.permute(0, 2, 1)  # (N, L, E)

        # Compute attention logits: (N, L)
        scores = torch.matmul(x_seq, self.q)  # (N, L)

        # Softmax over sequence length
        weights = F.softmax(scores, dim=-1)   # (N, L)

        # Weighted sum: (N, E)
        pooled = torch.sum(x_seq * weights.unsqueeze(-1), dim=1)

        # Restore shape
        return pooled.unsqueeze(-1).unsqueeze(-1)



class CrossAttentionPooling(nn.Module):
    """
    Cross-attention pooling:
        K = x_seq W_K                     (N, L, d_k)
        V = x_seq W_V                     (N, L, E)
        scores = q W_Q K^T / sqrt(d_k)   (N, 1, L)
        weights = softmax(scores)
        h = weights @ V                   (N, E)
    """

    def __init__(self, embed_dim, dim_key=None):
        super().__init__()
        if dim_key is None:
            dim_key = embed_dim
        self.scale = dim_key ** -0.5
        self.q = nn.Parameter(torch.empty(1, dim_key))
        self.W_K = nn.Linear(embed_dim, dim_key, bias=False)
        self.W_V = nn.Linear(embed_dim, embed_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.q, a=5**0.5)
        nn.init.kaiming_uniform_(self.W_K.weight, a=5**0.5)
        nn.init.kaiming_uniform_(self.W_V.weight, a=5**0.5)

    def forward(self, x):
        """
        x: (N, E, L, 1)
        returns: (N, E, 1, 1)
        """
        x = x.squeeze(-1)               # (N, E, L)
        x_seq = x.permute(0, 2, 1)      # (N, L, E)

        K = self.W_K(x_seq)             # (N, L, d_k)
        V = self.W_V(x_seq)             # (N, L, E)

        # scores: (N, 1, L)
        scores = torch.matmul(self.q, K.transpose(-2, -1)) * self.scale

        weights = F.softmax(scores, dim=-1)   # (N, 1, L)

        # (N, 1, E) -> (N, E)
        pooled = torch.matmul(weights, V).squeeze(1)

        return pooled.unsqueeze(-1).unsqueeze(-1)