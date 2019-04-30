`iotools` module (sub-directory) hosts APIs for data access. The codes are organized in the following submodules.

* `collates.py`
    * provides different methods to _collate_ batch data through pytorch [DataLoader](https://pytorch.org/tutorials/beginner/data_loading_tutorial.html#iterating-through-the-dataset).
* `parsers.py`
    * provides functions to convert data from input file to an appropriate format/shape for algorithms.
* `loader_factory.py`
    * provides APIs for constructing [DataLoader](https://pytorch.org/tutorials/beginner/data_loading_tutorial.html#iterating-through-the-dataset). 
* `datasets.py`
    * provides pytorch [Dataset](https://pytorch.org/tutorials/beginner/data_loading_tutorial.html#dataset-class) APIs for supported data structures.

## Concrete Example
Suppose we want to have the following data from input larcv files.
* Charge deposition profile in the voxelized 3D coordinate (nx,ny,nz,q) represented by `larcv::EventSparseTensor3D` ... with a string identifier "_data_".
* Semantic segmentation label for those points (nx,ny,nz,l) represented by `larcv::EventSparseTensor3D` ... with a string identifier "_label_".
... and maybe one more specification
* Include "batch ID" for training [uresnet_pytorch](https://github.com/Temigo/uresnet_pytorch) using [SparseConvNet](https://github.com/facebookresearch/SparseConvNet) package.

### How does it work?
First of all, **LArCVDataset** (in `datasets.py`) can interface `larcv` data files. This class can take arbitrary type and count of data products from the input files. At the construction, a set of data blobs should be specified. In this case, string keys "_data_" and "_label_". Each key should come with a _parser_ function, identified by a unique name of functions defined in `parsers.py`, and a list of input `larcv` data products identified by larcv convention (e.g. a string "sparse3d_aho" uniquely identifies `larcv::EventSparseTensor3D` with a label "aho"). 

In this example, we can use **parse_sparse3d(data)** function, which calls `larcv.fill_3d_pcloud()` with `data[0]` and `np.zeros(shape=[data[0].as_vector().size(),4],dtype=np.float32)` to be filled with (x,y,z,q). Note that, outside this example, you can define a parser function that takes `data` list with length larger than 1. For each data blob key string (i.e. "_data_" and "_label_" in this case), the output of a specified parser function executed with a list of input larcv data products is stored.

In order to add the "batch ID" per-event, we can use **CollateSparse** function, which adds "batch ID" to any data of type `numpy.ndarray` with 1D or 2D format. This includes our data which shape is (N,4) where N is number of points. 

Finally, we can construct our input data stream API in the form of `DataLoader` using APIs in `loader_factory.py`. In particular, **loader_from_config(cfg)** function allows us to use [this](https://github.com/DeepLearnPhysics/lartpc_mlreco3d/config/test_loader.cfg) configuration file for the construction of a loader instance. Here's the dump of the config file elements (written in [yaml](https://pyyaml.org/wiki/PyYAML) format).
```
iotool:
  batch_size: 64
  shuffle: False
  num_workers: 32
  collate_fn: CollateSparse
  sampler:
    name: RandomSequenceSampler
    batch_size: 64
  dataset:
    name: LArCVDataset
    data_dirs:
      - /gpfs/slac/staas/fs1/g/neutrino/kterao/data/dlprod_ppn_v10/combined
    schema:
      input_data:
        - parse_sparse3d
        - sparse3d_data
      segment_label:
        - parse_sparse3d
        - sparse3d_fivetypes
    flavour: train_512px
    limit_num_files: 10
```
