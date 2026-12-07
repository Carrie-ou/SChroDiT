from . import model, Conformations
from ._scripts import  *
from .Conformations import _conformations_init as Conformations
from .model.SChroDiT import SChroDiT
from .model.ChromoGen import ChromoGen


########################################
# Ways to initialize SChroDiT / ChromoGen
def from_file(filepath,**init_kwargs):
    return SChroDiT.from_file(filepath, **init_kwargs)

def from_files(epcot_filepath,diffuser_filepath,**init_kwargs):
    return SChroDiT.from_files(epcot_filepath,diffuser_filepath,**init_kwargs)
