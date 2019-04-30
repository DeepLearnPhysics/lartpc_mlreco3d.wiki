# What it is
This is a software repository for ML-based 3D data reconstruction (pattern recognition) for LArTPC detectors. The idea of "ML-based reco" uses ML algorithms for extracting physics features from data where multiple algorithms may be combined to represent a full data reconstruction chain. The code in this repository is based on [pytorch](https://pytorch.org/) and [larcv](https://github.com/DeepLearnPhysics/larcv2). 

# Repository description
* iotools ([repo](https://github.com/DeepLearnPhysics/lartpc_mlreco3d/tree/master/iotools), [wiki](https://github.com/DeepLearnPhysics/lartpc_mlreco3d/wiki/iotools))
    * contains data IO APIs
* config ([repo](https://github.com/DeepLearnPhysics/lartpc_mlreco3d/tree/master/config))
    * contains example/production configuration ASCII files
* test ([repo](https://github.com/DeepLearnPhysics/lartpc_mlreco3d/tree/master/test))
    * for hosting unit-test scripts
* utils ([repo](https://github.com/DeepLearnPhysics/lartpc_mlreco3d/tree/master/utils))
    * for hosting utility functions