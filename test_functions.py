import numpy as np
import math
from abc import ABC, abstractmethod
from utils.input_space import InputSpace
from utils.variables import Numerical, Categorical
from typing import Dict

class Objective(ABC):
    """Abstract base class for objective functions.
    """
    config: InputSpace
    costs: np.array

    @abstractmethod
    def evaluate(self, params: Dict) -> float:
        """Evaluate the objective function.

        Args:
            params (Dict): Dictionary of parameters.

        Returns:
            float: Objective function value.
        """
        pass

    def negative_obj(self, params: Dict) -> float:
        """Evaluate the negative of the objective function.

        Args:
            params (Dict): Dictionary of parameters.

        Returns:
            float: Negative of the objective function value.
        """
        return -self.evaluate(params)


class BoreholeMF(Objective):
    def __init__(self, flavor:str):
        '''Multi-fidelity version of the borehole function

        See https://arxiv.org/abs/2310.03298v1 for more details

        Args:
            flavor (str): One of "global_fitting" or "optimization". This determines
            the cost of the function evaluation for each of hte fidelity levels.
        '''
        self.config = InputSpace()

        bounds = {
            'T_u': [100, 1000],
            'H_u': [990, 1110],
            'H_l': [700, 820],
            'r': [100, 10000],
            'r_w': [0.05, 0.15],
            'T_l': [10, 500],
            'L': [1000, 2000],
            'K_w': [6000, 12000]
        }

        self.config.add_inputs([
            Numerical(name = name, lower=b[0], upper=b[1]) \
                for name, b in bounds.items()
        ])
        self.config.add_input(
            Categorical(name='fidelity', levels=['HF', 'LF1', 'LF2', 'LF3', 'LF4' ])
        )

        if flavor == 'global_fitting':
            self.costs = np.array([1000, 10, 10, 10, 10])
        elif flavor == 'optimization':
            self.costs = np.array([1000, 100, 10, 100, 10])


    def evaluate(self, params:Dict) -> float:
        
        if params['fidelity'] == 'HF':
            numerator = 2 * math.pi * params['T_u'] * (params['H_u'] - params['H_l'])
            den_term1 = math.log(params['r'] / params['r_w'])
            den_term2 = 1 + 2 * params['L'] * params['T_u']/ (den_term1 * params['r_w']**2 * params['K_w']) + \
                params['T_u']/params['T_l']
        
        elif params['fidelity'] == 'LF1':
            numerator = 2 * math.pi * params['T_u'] * (params['H_u'] - 0.8 *params['H_l'])
            den_term1 = math.log(params['r'] / params['r_w'])
            den_term2 = 1 + params['L'] * params['T_u']/(den_term1 * params['r_w']**2 *params['K_w']) + \
                params['T_u' ]/ params['T_l']
            
        elif params['fidelity'] == 'LF2':
            numerator = 2 * math.pi * params['T_u'] * (params['H_u'] - params['H_l'])
            den_term1 = math.log(params['r'] / params['r_w'])
            den_term2 = 1 + 8 * params['L'] * params['T_u']/(den_term1 * params['r_w']**2 *params['K_w']) + \
                0.75 * params['T_u' ]/ params['T_l']
            
        elif params['fidelity'] == 'LF3':
            numerator = 2 * math.pi * params['T_u'] * (1.09 * params['H_u'] - params['H_l'])
            common_term = math.log(params['r'] / params['r_w']) 
            
            den_term1 = common_term + math.log(4)
            
            den_term2 = 1 + 3 * params['L'] * params['T_u']/(common_term * params['r_w']**2 *params['K_w']) + \
                params['T_u' ]/ params['T_l']
        
        elif params['fidelity'] == 'LF4':
            numerator = 2 * math.pi * params['T_u'] * (1.05 * params['H_u'] - params['H_l'])
            common_term = math.log(params['r'] / params['r_w']) 
            
            den_term1 = common_term + math.log(2)
            
            den_term2 = 1 + 3 * params['L'] * params['T_u']/(common_term * params['r_w']**2 *params['K_w']) + \
                params['T_u' ]/ params['T_l']
            
        else:
            raise RuntimeError
    
        return numerator / den_term1 / den_term2

class SasenaMF(Objective):
    '''Multi-fidelity version of the Sasena function

    See https://arxiv.org/abs/2310.03298v1 for more details
    '''
    def __init__(self):
        self.config = InputSpace()
        
        self.config.add_input(Numerical(name = 'x', lower=0, upper=10))
        self.config.add_input(
            Categorical(name='fidelity', levels=['HF', 'LF1', 'LF2'])
        )
        
        self.costs = np.array([1000, 1, 1])

    def evaluate(self, params:Dict) -> float:
        x = params['x']
        if params['fidelity'] == 'HF':
            return -np.sin(x) - np.exp(x / 10) + 10
        elif params['fidelity'] == 'LF1':
            return -np.sin(0.95 * x) - np.exp(x / 50) + 0.03 * (x - 2) ** 2 + 10.3
        elif params['fidelity'] == 'LF2':
            return -np.sin(0.8 * x) - np.exp(x / 50) + 0.03 * (x - 2) ** 2 + 8
        else:
            raise RuntimeError
