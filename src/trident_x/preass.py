import numpy as np

import torch
import torch.nn as nn

import poseigen_seaside.basics as se

import trident_x.utils as tu
import trident_x.prongs as tp


class SimpNet(nn.Module):
    def __init__(self, 
                 dim_i = (8,1,1), dim_f = (1,1,1),                  
                 P1_mods = 3, P1_cf_i = 50, P1_cf_ns = 1, P1_cf_pu = 10,
                 P1_dropout = None, 
                 norm = 'batch', order = 'before', bias = True,
                 activations = nn.ReLU(), activation_f = None): 
        
        super(SimpNet, self).__init__()
        
        self.P1 = nn.Sequential(* tp.Prong_X(dim_i, dim_f, mods = P1_mods, 
                                          cf_i = P1_cf_i, cf_ns = P1_cf_ns, cf_pu = P1_cf_pu,
                                          dropout = P1_dropout, activations = activations,
                                          norm = norm, order = order, bias = bias,
                                          out = True, activation_f = activation_f))                       
                                
    def forward(self,x):
        x = self.P1(x)
        return x
    
    SimpNetDict = {'dim_i': [[(8,1,1)],'cat'], #Set as a single dim_i
                   'dim_f': [[(1,1,1)],'cat'], #Set as a single dim_f
                   
                   'P1_mods': [[1,5], 'int'],
                   'P1_cf_i': [[5,50],'int'],
                   'P1_cf_ns': [[1, 1.6], 'cat'],
                   'P1_dropout': [[0,0.5], 'float'],
                   
                   'activations': [[nn.ReLU(), nn.LeakyReLU()], 'cat'],
                   'activation_f': [[None], 'cat']}
    



class  StandardNN(nn.Module): 
        
    def __init__(self, 
                 dim_i = (1,249,4), dim_f = (1,1,1),
                 mid_f = 200, mid_l = 10, 

                 P1_mods = 3, P1_mods_ns = 0.3, 
                 P1_ck_base = 5, P1_ck_i = 13, 
                 P1_pool_func = nn.MaxPool2d, P1_pool_k2s = 1,

                 P2_mods = 3,
                 P2_cf_pu_m = 1, P2_dropout = 0.2, 

                 cf_ns = 1, #####
                 activations = nn.ReLU(), activation_f = None,
                 norm = 'batch', order = 'before'):
        
        super(StandardNN, self).__init__()

        dim_mid = (mid_f, mid_l, 1)

        P1_args = {'dim_i': dim_i, 'dim_f': dim_mid,
                   'mods': P1_mods, 'mods_ns': P1_mods_ns,
                   'cf_ns': cf_ns,
                   'ck_base': P1_ck_base, 'ck_i': P1_ck_i,
                   'pool_k2s': P1_pool_k2s, 'pool_func': P1_pool_func,
                   'activations': activations, 'norm': norm, 'order': order}
        
        self.P1 = nn.Sequential(*tp.Prong_Y(**P1_args))

        P2_args = {'dim_i': dim_mid, 'dim_f': dim_f,
                   'mods': P2_mods,
                   'cf_ns': cf_ns, 'cf_pu': P2_cf_pu_m * mid_f,
                   'activations': activations, 'activation_f': activation_f,
                   'norm': norm, 'order': order,
                   'dropout': P2_dropout, 'out': True}
        
        self.P2 = nn.Sequential(*tp.Prong_X(**P2_args))
        
    def forward(self, x):

        x = self.P1(x)
        x = self.P2(x)

        return x
    


stand_args = {'dim_i': (1,249,4), 
              'dim_f': (1,1,1),
              'mid_f': 200, 'mid_l': 10, 
              
              'P1_mods': 3, 'P1_mods_ns': 0.3, 
              'P1_ck_base': 5, 'P1_ck_i': 13, 
              'P1_pool_func': nn.MaxPool2d, 'P1_pool_k2s': 1,
              
              'P2_mods': 3,'P2_cf_pu_m': 1, 'P2_dropout': 0.2, 

              'cf_ns': 1,
              
              'activations': nn.ReLU(), 'activation_f': None,
              'norm': 'batch', 'order': 'before'}

stand_dict = {'dim_i': [[(1,249,4)],'cat'],
              'dim_f': [[(2,1,1)],'cat'],
              'mid_f': [[50, 150, 250, 350, 450],'cat'],
              'mid_l': [[1, 15, 25, 50], 'cat'], 
              
              'P1_mods': [[2, 4, 6], 'cat'], 
              'P1_mods_ns': [[0.3, 0.5], 'cat'], 
              'P1_ck_base': [[1, 5, 10], 'cat'],
              'P1_ck_i': [[11, 14, 17, 20], 'cat'],
              'P1_pool_func': [[nn.MaxPool2d],'cat'],
              'P1_pool_k2s': [[1],'cat'],
              
              'P2_mods': [[1, 2, 3], 'cat'],
              'P2_cf_pu_m': [[0.5, 1, 2], 'cat'], 
              'P2_dropout': [[0, 0.1, 0.2], 'cat'], 

              'cf_ns': [[1, 1.1, 1.2], 'cat'],              
              'activations': [[nn.ReLU(), nn.LeakyReLU()], 'cat'],
              'activation_f': [[None], 'cat'],
              'norm': [[None, 'batch', 'rms', 'layer'], 'cat'],
              'order': [['before', 'after'], 'cat']}



class DivoNet(nn.Module):
    
    def __init__(self, 
                 dim_i = (8,1,1),
                 two_outs = False, 
                 comb = 'sub', 
                 P1_mods = 3, P1_cf_i = 50, P1_cf_ns = 1, P1_dropout = None, 
                 P1_cf_pu = 10,
                 norm = 'batch', order = 'before', bias = True,
                 activations = nn.ReLU(), activation_f = None): 
        
        super(DivoNet, self).__init__()

        #DivoNet always outputs a SINGLE VALUE 

        outies = 2 if two_outs else 1
        if two_outs is False: comb = None

        prong_out = (outies,1,1)
        
        self.P1 = nn.Sequential(* tp.Prong_X(dim_i, prong_out, mods = P1_mods, 
                                          cf_i = P1_cf_i, cf_ns = P1_cf_ns, cf_pu = P1_cf_pu,
                                          dropout = P1_dropout, activations = activations,
                                          norm = norm, order = order, bias = bias,
                                          out = True, activation_f = None))      

        if comb is not None: 
            if comb == 'div': self.Comb = tu.DivideLayer()
            if comb == 'sub': self.Comb = tu.SubtractLayer()
        else: self.Comb = nn.Identity()

        self.actf = nn.Identity() if activation_f is None else activation_f

                                
    def forward(self,x):
        x = self.P1(x)
        x = self.Comb(x)
        x = self.actf(x)

        if torch.any(torch.isnan(x)):
            print('OUTPUTTING NAN, WE GOT A PROBLEM HERE.')

        return x
    
    DivoNetDict = {'dim_i': [[(8,1,1)],'cat'], #Set as a single dim_i
                   
                   'two_outs': [[True, False], 'cat'],
                   'comb': [[True, False], 'cat'],
                   
                   'P1_mods': [[1,5], 'int'],
                   'P1_cf_i': [[5,50],'int'],
                   'P1_cf_ns': [[1, 1.6], 'cat'],
                   'P1_dropout': [[0,0.5], 'float'],
                   
                   'activations': [[nn.ReLU(), nn.LeakyReLU()], 'cat'],
                   'activation_f': [[None], 'cat']}
    

#=====================================

class  RegularNN(nn.Module): 
        
    def __init__(self, 
                 dim_i = (1,249,4), dim_f = (1,1,1),
                 mid_f = 200,

                 P1_cf_i = None,
                 P1_ck_i = 13, P1_ck_base = 5,
                 P1_pool_func = nn.MaxPool2d,
                 P1_pk_base = 2, P1_pk_s = 2, 

                 P2_mods = 3,
                 P2_cf_pu_m = 1, P2_dropout = 0.2, 

                 cf_ns = 1, #####
                 activations = nn.ReLU(), activation_f = None,
                 norm = 'batch', order = 'before'):
        
        super(RegularNN, self).__init__()

        dim_mid = (mid_f, 1, 1)

        P1_args = {'dim_i': dim_i, 'dim_f': dim_mid,
                   
                   'cf_ns': cf_ns, 'cf_i': P1_cf_i, 
                   'ck_i': P1_ck_i, 'ck_base': P1_ck_base,

                   'pool_func': P1_pool_func, 
                   'pk_base': P1_pk_base, 'pk_s': P1_pk_s, 
                   'activations': activations, 'norm': norm, 'order': order}
        
        self.P1 = nn.Sequential(*tp.Prong_W(**P1_args))

        P2_args = {'dim_i': dim_mid, 'dim_f': dim_f,
                   'mods': P2_mods,
                   'cf_ns': cf_ns, 'cf_pu': P2_cf_pu_m * mid_f,
                   'activations': activations, 'activation_f': activation_f,
                   'norm': norm, 'order': order,
                   'dropout': P2_dropout, 'out': True}
        
        self.P2 = nn.Sequential(*tp.Prong_X(**P2_args))
        
    def forward(self, x):

        x = self.P1(x)
        x = self.P2(x)

        return x
    

reg_args = {'dim_i': (1,249,4), 
              'dim_f': (1,1,1),
              'mid_f': 200,
              
              'P1_cf_i': None,
              'P1_ck_i': 13, 'P1_ck_base': 5,
              'P1_pool_func': nn.MaxPool2d,
              'P1_pk_base': 2, 'P1_pk_s': 2, 

              'P2_mods': 3,'P2_cf_pu_m': 1, 'P2_dropout': 0.2, 

              'cf_ns': 1,
            
              'activations': nn.ReLU(), 'activation_f': None,
              'norm': 'batch', 'order': 'before'}

reg_dict = {'dim_i': [[(1,249,4)],'cat'],
              'dim_f': [[(1,1,1)],'cat'],
              'mid_f': [[150, 250, 350, 450],'cat'],
              
              'P1_cf_i': [[25, 50, 100], 'cat'],
              'P1_ck_i': [[8, 11, 14, 17, 20], 'cat'],
              'P1_ck_base': [[5, 7, 9], 'cat'],
              
              'P1_pool_func': [[nn.MaxPool2d, nn.AvgPool2d],'cat'],
              'P1_pk_base': [[0, 2, 4], 'cat'],
              'P1_pk_s': [[2, 3, 4], 'cat'],

              
              'P2_mods': [[1, 2, 3], 'cat'],
              'P2_cf_pu_m': [[0.5, 1, 2], 'cat'], 
              'P2_dropout': [[0, 0.1, 0.2], 'cat'], 

              'cf_ns': [[1, 1.1, 1.2], 'cat'],              
              'activations': [[nn.ReLU(), nn.LeakyReLU()], 'cat'],
              'activation_f': [[None], 'cat'],
              'norm': [[None, 'batch', 'rms', 'layer'], 'cat'],
              'order': [['before', 'after'], 'cat']}


def Reset_RegularNN(regularnn):
    #ds consists of a "conv" and a "dense" module. Need to go through each one, see if its a conv and reset if so. 

    lconvs, ldens = len(regularnn.P1), len(regularnn.P2)

    for i in np.arange(lconvs): 
        if isinstance(regularnn.P1[i], nn.Conv2d): 
            regularnn.P1[i].reset_parameters()
    
    for i in np.arange(ldens): 
        if isinstance(regularnn.P2[i], nn.Conv2d): 
            regularnn.P2[i].reset_parameters()

    return regularnn


#=====================================================

class Dual_SimpNet(nn.Module):
    def __init__(self,
                 A_dim_i = (8,1,1), B_dim_i = (8,1,1), 
                 dim_f = (1,1,1), 
                 
                 P1_mods = 3, P1_cf_m = 5, 
                 P2_mods = 3, P2_cf_pu = 2, P2_dropout = None, 
                 
                 cf_ns = 1, 
                 norm = 'batch', order = 'before', bias = True,
                 activations = nn.ReLU(), activation_f = None): 
        
        super(Dual_SimpNet, self).__init__()

        #-----------------------------
        A_dim_mid = (int(A_dim_i[0] * P1_cf_m), 1, 1)
        self.P1A = nn.Sequential(* tp.Prong_X(A_dim_i, A_dim_mid, mods = P1_mods, 
                                              cf_i = None, cf_ns = cf_ns, cf_pu = None,
                                              dropout = None, activations = activations,
                                              norm = norm, order = order, bias = bias,
                                              out = False, activation_f = None))       

        B_dim_mid = (int(B_dim_i[0] * P1_cf_m), 1, 1)
        self.P1B = nn.Sequential(* tp.Prong_X(B_dim_i, B_dim_mid, mods = P1_mods, 
                                              cf_i = None, cf_ns = cf_ns, cf_pu = None,
                                              dropout = None, activations = activations,
                                              norm = norm, order = order, bias = bias,
                                              out = False, activation_f = None))      

        AB_dim_mid = (A_dim_mid[0] + B_dim_mid[0], 1, 1)
        AB_cf_pu = int(AB_dim_mid[0] * P2_cf_pu)
        self.P2 = nn.Sequential(* tp.Prong_X(AB_dim_mid, dim_f, mods = P2_mods, 
                                              cf_i = None, cf_ns = cf_ns, cf_pu = AB_cf_pu,
                                              dropout = P2_dropout, activations = activations,
                                              norm = norm, order = order, bias = bias,
                                              out = True, activation_f = activation_f))      


    def forward(self,x1, x2):
        x1 = self.P1A(x1)
        x2 = self.P1B(x2)
        xcomb = torch.cat([x1, x2], dim = 1)
        xcomb = self.P2(xcomb)
        return xcomb
    
def Reset_Dual_SimpNet(dual_simpnet):
    #ds consists of a "conv" and a "dense" module. Need to go through each one, see if its a conv and reset if so. 

    p1a_lays, p1b_lays, p2_lays = len(dual_simpnet.P1A), len(dual_simpnet.P1B), len(dual_simpnet.P2)

    for i in np.arange(p1a_lays): 
        if isinstance(dual_simpnet.P1A[i], nn.Conv2d): 
            dual_simpnet.P1A[i].reset_parameters()
    
    for i in np.arange(p1b_lays): 
        if isinstance(dual_simpnet.P1B[i], nn.Conv2d): 
            dual_simpnet.P1B[i].reset_parameters()

    for i in np.arange(p2_lays): 
        if isinstance(dual_simpnet.P2[i], nn.Conv2d): 
            dual_simpnet.P2[i].reset_parameters()
    
    return dual_simpnet
    
    
Dual_SimpNet_dict = {'A_dim_i': [[(8,1,1)],'cat'], #Set as a single dim_i
                        'B_dim_i': [[(8,1,1)],'cat'],
                        'dim_f': [[(1,1,1)],'cat'], #Set as a single dim_f
                        
                        'P1_mods': [[1, 5], 'int'],
                        'P1_cf_m': [[0.5, 1, 1.5, 2], 'cat'],

                        'P2_mods': [[1, 5], 'int'],
                        'P2_cf_pu': [[0.5, 1, 1.5, 2], 'cat'],
                        'P2_dropout': [[0, 0.1, 0.2], 'cat'],
                        
                        'cf_ns': [[1], 'cat'],
                        'norm': [[None, 'batch', 'rms', 'layer'], 'cat'],
                        'order': [['before', 'after'], 'cat'],
                        'activations': [[nn.ReLU(), nn.LeakyReLU()], 'cat'],
                        'activation_f': [[None], 'cat']}




class Dual_SimpNet_2O(nn.Module):
    
    '''2O = 2 Output for uncertainty. The 2nd output is softplus to limit it'''
    
    def __init__(self,
                 A_dim_i = (8,1,1), B_dim_i = (8,1,1), 
                 dim_f = (1,1,1), 
                 
                 P1_mods = 3, P1_cf_m = 5, 
                 P2_mods = 3, P2_cf_pu = 2, P2_dropout = None, 
                 
                 cf_ns = 1, 
                 norm = 'batch', order = 'before', bias = True,
                 activations = nn.ReLU(), activation_f = None): 
        
        super(Dual_SimpNet_2O, self).__init__()

        #-----------------------------

        P_inner_args = {'cf_i':None, 'cf_ns':cf_ns, 'cf_pu':None, 
                          'dropout':None, 'activations':activations,
                          'norm':norm, 'order':order, 'bias':bias,
                          'out':False, 'activation_f':None}
        
        A_dim_mid = (int(A_dim_i[0] * P1_cf_m), 1, 1)
        self.P1A = nn.Sequential(*tp.Prong_X(A_dim_i, A_dim_mid, mods = P1_mods, **P_inner_args))

        B_dim_mid = (int(B_dim_i[0] * P1_cf_m), 1, 1)
        self.P1B = nn.Sequential(*tp.Prong_X(B_dim_i, B_dim_mid, mods = P1_mods, **P_inner_args))

        C_dim_in = (A_dim_mid[0] + B_dim_mid[0], 1, 1)
        C_cf_pu = int(C_dim_in[0] * P2_cf_pu)

        P2_args = {'dim_i': C_dim_in, 'dim_f': dim_f, 
                   'mods':P2_mods, 
                   'cf_i':None, 'cf_ns':cf_ns, 'cf_pu':C_cf_pu,
                   'dropout':P2_dropout, 'activations':activations,
                   'norm':norm, 'order':order, 'bias':bias,
                   'out':True}

        self.P2A = nn.Sequential(* tp.Prong_X(**P2_args, activation_f = activation_f))
        self.P2B = nn.Sequential(* tp.Prong_X(**P2_args, activation_f = nn.Softplus()))
        

    def forward(self,x1, x2):
        x1 = self.P1A(x1)
        x2 = self.P1B(x2)
        xcomb = torch.cat([x1, x2], dim = 1)
        xcomb = torch.cat([self.P2A(xcomb), 
                           torch.log(self.P2B(xcomb) + 1e-6)],
                           dim = -1)
        return xcomb
    

def Reset_Dual_SimpNet_2O(dual_simpnet):
    #ds consists of a "conv" and a "dense" module. Need to go through each one, see if its a conv and reset if so. 

    p1a_lays, p1b_lays, p2a_lays, p2b_lays = len(dual_simpnet.P1A), len(dual_simpnet.P1B), len(dual_simpnet.P2A), len(dual_simpnet.P2B)

    for i in np.arange(p1a_lays): 
        if isinstance(dual_simpnet.P1A[i], nn.Conv2d): 
            dual_simpnet.P1A[i].reset_parameters()
    
    for i in np.arange(p1b_lays): 
        if isinstance(dual_simpnet.P1B[i], nn.Conv2d): 
            dual_simpnet.P1B[i].reset_parameters()

    for i in np.arange(p2a_lays): 
        if isinstance(dual_simpnet.P2A[i], nn.Conv2d): 
            dual_simpnet.P2A[i].reset_parameters()

    for i in np.arange(p2b_lays): 
        if isinstance(dual_simpnet.P2B[i], nn.Conv2d): 
            dual_simpnet.P2B[i].reset_parameters()
    
    return dual_simpnet