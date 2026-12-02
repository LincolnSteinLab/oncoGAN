#!/usr/local/bin/python3

import warnings
warnings.filterwarnings(action="ignore", message="h5py is running against HDF5")

import click
from caloforest_training import TrainCaloForest, UseCaloForest
from oncoGAN import availTumors, oncoGAN

@click.group()
def cli():
    pass

cli.add_command(availTumors)
cli.add_command(oncoGAN)
cli.add_command(TrainCaloForest)
cli.add_command(UseCaloForest)
if __name__ == '__main__':
    cli()
