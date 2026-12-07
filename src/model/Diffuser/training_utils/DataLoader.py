'''
Greg Schuette 2023
'''
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import torch 

# Imports within this package
from .ConfigDataset import ConfigDataset
from .EmbeddedRegions import EmbeddedRegions

class DataLoader:

    def __init__(
        self,
        config_ds,
        embedded_regions=None,
        drop_unmatched_pairs=True, # Should we drop the unneeded rows in the embedder object?
        shuffle = True,
        batch_size=64,
        n_batches_to_queue=1,
        # By default, should use fewer workers than batches to queue (unless only one batch to queue) so that
        # the torch processes -- which themselves utilize multithreading -- don't conflict too much.
        # That said, each step here is far faster than the training iterations, so simply having the next batch 
        # prepare in the background is sufficient to ensure the data preparation doesn't slow down training. 
        max_workers = 1
    ):

        '''
        NOTE: This assumes that any unmatched region lengths have already been removed from the embeddedregions
        object. 
        '''

        # Basic attributes
        self.configs = config_ds
        self.embedded_regions = embedded_regions
        self.shuffle = shuffle
        self.batch_size = batch_size 
        self.epoch = 0 
        self.internal_idx = 0 
        n_batches_to_queue = int(n_batches_to_queue) if isinstance(n_batches_to_queue,float) and int(n_batches_to_queue)==n_batches_to_queue else n_batches_to_queue
        assert isinstance(n_batches_to_queue,int) and n_batches_to_queue > 0, (
            "n_batches_to_queue must be a positive integer, but received "
            f"{n_batches_to_queue if isinstance(n_batches_to_queue,int) else type(n_batches_to_queue)}"
        )
        
        # Ease our notation. 
        con, er = self.configs, self.embedded_regions
        
        # Ensure input objects are correct
        msg = ''
        if type(con) != ConfigDataset:
            msg+= f'Expected config_ds to be a ConfigDataset object. Received {type(con)}.'
        if type(er) != EmbeddedRegions and er is not None: 
            if msg != '':
                msg+='\n'
            msg+=f'Expected embeddedregions to be an EmbeddedRegions object or NoneType. Received {type(er)}.'
        if len(er.length_index.unique()) > 1: 
            if msg != '':
                msg+='\n'
            msg+= f'The EmbeddedRegions object must have only one region to match the capabilities of the Coordinates object.'
        if msg!= '':
            raise Exception(msg) 
        
        # Combine the relevant information from con into a DataFrame for easy manipulation/
        df = pd.DataFrame()
        df['coord_idx'] = con.start_indices # Starting position, first index position of con.coords
        df['Chromosome'] = ''
        df['Genomic_Index'] = con.genomic_index[con.start_indices] # Starting position, genomic index of chromosome
        
        # Fill in the chromosome position
        s = df['coord_idx'] 
        todo = np.ones(len(df),dtype=bool) # Saves some time with comparisons in the loop
        for _,row in con.coord_info.iterrows():
            idx = todo & (s <= row['idx_max']) & (s >= row['idx_min'])
            df.loc[idx,'Chromosome'] = row['Chromosome'] 
            todo&= ~idx

        # Handle the EmbeddedRegions object's indices, if it exists
        if er is not None: 
            # Place the data in a DataFrame for easy comparison with the configuration data
            df2 = pd.DataFrame()
            df2['Chromosome'] = er.chrom_index.values
            df2['Genomic_Index'] = er.genomic_index.values

            # Free memory by dropping the unused embeddings
            if drop_unmatched_pairs: 
                #drop_idx = er.index[df.merge(df2,indicator=True,how='right')['_merge'] == 'right_only']
                drop_idx = df2.merge(df,indicator=True,how='left')
                drop_idx = drop_idx[ drop_idx['_merge'].values == 'left_only' ][['Chromosome','Genomic_Index']].drop_duplicates()
                drop_idx = [(er.length_index[0],*drop_idx.iloc[i].values) for i in range(len(drop_idx))]
                self.embedded_regions.drop(index=drop_idx) # Pretty sure we can just do er.drop, but pointer vs not always gets me...
                del drop_idx

            # This reduces our choices to the regions present in both objects 
            df = df.merge(df2,how='inner')
            del df2

            # Get the index for embedding
            length = er.length_index[0]
            embed_idx = np.array([
                [length for k in range(len(df))],
                df['Chromosome'].values,
                df['Genomic_Index'].values
            ]).T
            df['embed_idx'] = pd.MultiIndex.from_tuples(
                list(map(tuple,embed_idx)),
                names=list(er.index.names)
            )
            del embed_idx

        if not con.two_channels: 
            # Must account for maternal vs paternal copies/duplicates
            idx1 = df['coord_idx'].values
            coord_idx = [(i,'mat') for i in idx1]
            coord_idx.extend([(i,'pat') for i in idx1])
            df = pd.concat([df,df])
            df['coord_idx'] = coord_idx
            del coord_idx 

        # Make the index an attribute of this object and
        # shuffle the index for the first epoch (if desired).
        self.index = df
        self.num_replicas = 1
        self.rank = 0
        if shuffle:
            self.reshuffle()

        # Finally, begin preparing batches for the training process. 
        # Include an executor with only one worker that handles processes
        # that may otherwise experience racing issues so that they can be run 
        # in the background. 
        self.index_executor = ThreadPoolExecutor(max_workers = 1)
        self.executor = ThreadPoolExecutor(max_workers = max_workers)
        self.futures = []
        for _ in range(n_batches_to_queue):
            self.__queue_batch()

    @property
    def embed_idx(self):
        return self.index['embed_idx']

    @property
    def coord_idx(self):
        return self.index['coord_idx']

    @property
    def device(self):
        return self.configs.device

    def __len__(self):
        return len(self.index)
        
    def reshuffle(self):
        # Re-shuffle the (already-DP-sharded) index for a new epoch.
        #
        # NOTE: do NOT call self._apply_stride() here. The index is sharded to
        # this rank exactly ONCE, by set_distributed() at Trainer init (which
        # calls _apply_stride). Calling _apply_stride() again on every epoch
        # boundary re-applies iloc[rank::num_replicas] to an ALREADY-sharded
        # index, shrinking it ~4x per epoch. After ~6-7 epochs the shard drops
        # below batch_size and __idx_to_fetch() can never fill a batch, spinning
        # forever (ThreadPoolExecutor worker deadlock -> main-thread futex_wait
        # on submit().result(), surfacing as a 30-min NCCL collective timeout).
        # This was the deterministic ~13458-step training wedge. See
        # scripts/diagnostics/sim_dataloader_wedge.py for the arithmetic proof.
        self.index = self.index.sample(frac=1)

    def reset_index(self):
        self.internal_idx = 0
        self.epoch += 1
        if self.shuffle:
            self.reshuffle()

    def set_distributed(self, num_replicas, rank):
        self.num_replicas = num_replicas
        self.rank = rank
        self._apply_stride()

    def _apply_stride(self):
        if self.num_replicas > 1:
            self.index = self.index.iloc[self.rank::self.num_replicas].reset_index(drop=True)

    '''
    def __next(self):
        i = self.internal_idx
        j = min(i+self.batch_size,len(self))
        self.internal_idx = j 

        # Get the embeddings (if desired)
        if self.embedded_regions is None:
            embeddings = None
        else:
            embeddings = self.embedded_regions.fetch(self.embed_idx[i:j]).to(self.device)

        # Get the distance maps 
        dist_maps = self.configs.fetch(self.coord_idx[i:j].tolist())
        
        # Reset the index, if necessary
        if self.internal_idx == len(self):
            self.reset_index()

        return dist_maps, embeddings 
    '''

    def __idx_to_fetch(self,config_indices=None,embedding_indices=None):
        if config_indices is None:
            config_indices = []

        # Filling ONE batch should cross at most one epoch boundary (tail of one
        # epoch + head of the next). If we wrap 3+ times trying to fill a single
        # batch, the per-epoch index has shrunk below batch_size and the loop
        # would otherwise spin forever (the ThreadPoolExecutor worker wedges and
        # the main thread futex_waits on submit().result()). Fail fast instead.
        resets = 0
        while True:
            i = self.internal_idx
            j = self.internal_idx = min(i+self.batch_size-len(config_indices),len(self))
            config_indices+= self.coord_idx[i:j].tolist()
            if self.embedded_regions is None:
                embedding_indices = None
            elif embedding_indices is None:
                embedding_indices = self.embed_idx[i:j]
            else:
                embedding_indices = pd.concat([embedding_indices,self.embed_idx[i:j]])

            if j == len(self):
                self.reset_index()
                resets += 1
                if resets > 2:
                    raise RuntimeError(
                        f'DataLoader could not fill a batch of {self.batch_size} after '
                        f'{resets} epoch wraps (epoch={self.epoch}, index len={len(self)}, '
                        f'accumulated={len(config_indices)}). The per-rank index has shrunk '
                        f'below batch_size -- indicates a sharding bug. Aborting instead of '
                        f'spinning forever (would otherwise surface as a 30-min NCCL timeout).')
                if len(config_indices) < self.batch_size:
                    continue

            return config_indices, embedding_indices

    def __next(self):
        import time as _time
        # Avoid racing issues by using the single-threaded executor to
        # decide which indices include in this batch.
        # [DIAG] _t_* segment timers are read by Trainer._slow_warn on a slow fetch
        # to localize the wedge: idx (index_executor incl. reshuffle) vs emb_fetch
        # (pandas .loc + stack) vs emb_to (CPU->GPU H2D) vs cfg_fetch (cdist) vs
        # cfg_to (H2D). Written from this executor thread, read from main; benign
        # race on diagnostic floats.
        _t0 = _time.perf_counter()
        config_indices, embedding_indices = self.index_executor.submit(self.__idx_to_fetch).result()
        self._t_idx = _time.perf_counter() - _t0

        # Get the embeddings (if desired)
        if embedding_indices is None:
            embeddings = None
            self._t_emb_fetch = 0.0
            self._t_emb = 0.0
        else:
            _t0 = _time.perf_counter()
            _emb = self.embedded_regions.fetch(embedding_indices)
            self._t_emb_fetch = _time.perf_counter() - _t0
            _t0 = _time.perf_counter()
            embeddings = _emb.to(self.device)
            self._t_emb = _time.perf_counter() - _t0

        # Get the distance maps
        _t0 = _time.perf_counter()
        _dm = self.configs.fetch(config_indices)
        self._t_cfg_fetch = _time.perf_counter() - _t0
        _t0 = _time.perf_counter()
        dist_maps = _dm.to(self.device)
        self._t_cfg = _time.perf_counter() - _t0

        return dist_maps, embeddings
    
    def __queue_batch(self):
        self.futures.append(self.executor.submit(self.__next))
        
    def __next__(self):
        self.__queue_batch()
        fut = self.futures.pop(0)
        # [DIAG] Poll with a timeout instead of a bare .result(): ThreadPoolExecutor
        # futures have NO deadline, so a wedged worker thread would block here
        # forever and surface only as a 30min NCCL collective timeout (the
        # confirmed 16308/16319 failure mode). 180s is ~280x a normal fetch; the
        # Trainer watchdog dumps all-thread stacks at 60s, and we raise here at
        # 180s so the job fails FAST with a real Python traceback (pinpointing
        # the wedge) instead of a silent multi-hour hang.
        _waited = 0.0
        while True:
            try:
                return fut.result(timeout=5.0)
            except TimeoutError:
                _waited += 5.0
                if _waited >= 180.0:
                    raise RuntimeError(
                        'DataLoader batch unresolved after 180s; worker thread '
                        'wedge suspected (see Trainer watchdog stack dump).')
