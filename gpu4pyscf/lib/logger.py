# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
import time
import threading
import cupy
from pyscf import lib
from pyscf import __config__

INFO = lib.logger.INFO
NOTE = lib.logger.NOTE
WARN = lib.logger.WARN
DEBUG = lib.logger.DEBUG
DEBUG1= lib.logger.DEBUG1
DEBUG2= lib.logger.DEBUG2
TIMER_LEVEL = lib.logger.TIMER_LEVEL
flush = lib.logger.flush

process_clock = time.process_time
perf_counter = time.perf_counter


def init_timer(rec):
    e0 = cupy.cuda.Event()
    e0.record()
    wall = perf_counter()
    return (process_clock(), wall, e0)

def timer(rec, msg, cpu0=None, wall0=None, gpu0=None):
    timer_level = getattr(rec, 'TIMER_LEVEL', TIMER_LEVEL)
    if gpu0:
        t0, w0, e0 = process_clock(), perf_counter(), cupy.cuda.Event()
        e0.record()
        if rec.verbose >= timer_level:
            e0.synchronize()
            flush(rec, '    CPU time for %-50s %9.2f sec, wall time %9.2f sec, GPU time %9.2f ms'
                  % (msg, t0-cpu0, w0-wall0, cupy.cuda.get_elapsed_time(gpu0,e0)))
        return t0, w0, e0
    elif wall0:
        t0, w0 = process_clock(), perf_counter()
        if rec.verbose >= timer_level:
            flush(rec, '    CPU time for %s %9.2f sec, wall time %9.2f sec'
                  % (msg, t0-cpu0, w0-wall0))
        return t0, w0
    else:
        t0 = process_clock()
        if rec.verbose >= timer_level:
            flush(rec, '    CPU time for %s %9.2f sec' % (msg, t0-cpu0))
        return t0,

def timer_silent(rec, cpu0=None, wall0=None, gpu0=None):
    if gpu0:
        t0, w0, e0 = process_clock(), perf_counter(), cupy.cuda.Event()
        e0.record()
        e0.synchronize()
        return t0-cpu0, w0-wall0, cupy.cuda.get_elapsed_time(gpu0,e0)
    elif wall0:
        t0, w0 = process_clock(), perf_counter()
        return t0-cpu0, w0-wall0
    else:
        t0 = process_clock()
        return t0-cpu0,


def _timer_debug1(rec, msg, cpu0=None, wall0=None, gpu0=None, sync=True):
    if rec.verbose >= DEBUG1:
        return timer(rec, msg, cpu0, wall0, gpu0)
    elif gpu0:
        t0, w0, e0 = process_clock(), perf_counter(), cupy.cuda.Event()
        e0.record()
        return t0, w0, e0
    elif wall0:
        t0, w0 = process_clock(), perf_counter()
        return t0, w0
    else:
        t0 = process_clock()
        return t0,

def _timer_debug2(rec, msg, cpu0=None, wall0=None, gpu0=None, sync=True):
    if rec.verbose >= DEBUG2:
        return timer(rec, msg, cpu0, wall0, gpu0)
    elif gpu0:
        t0, w0, e0 = process_clock(), perf_counter(), cupy.cuda.Event()
        e0.record()
        return t0, w0, e0
    elif wall0:
        t0, w0 = process_clock(), perf_counter()
        return t0, w0
    else:
        t0 = process_clock()
        return t0,

def print_mem_info(rec):
    mempool = cupy.get_default_memory_pool()
    used_mem = mempool.used_bytes()
    free_mem = mempool.free_bytes()
    free_blocks = mempool.n_free_blocks()
    mem_avail = cupy.cuda.runtime.memGetInfo()[0]
    flush(rec, f'mem_info: unallocated={mem_avail/1024**2:.2f} MB, '
          f'used={used_mem/1024**2:.2f} MB, free={free_mem/1024**2:.2f} MB, '
          f'free_blocks={free_blocks}')
    return mem_avail + free_mem

# Progress lines of long loops (Progress): the first once a loop has run for
# PROGRESS_AFTER seconds, then one at every PROGRESS_STEP percent, all with
# Logger.info (as lib.logger.Progress of the CPU tree of this workspace)
PROGRESS_AFTER = getattr(__config__, 'PROGRESS_AFTER', 30.)
PROGRESS_STEP = getattr(__config__, 'PROGRESS_STEP', 10)

class Progress:
    '''Progress lines of a loop that may take long:

        XC second derivatives, pair terms: 40% of the grid after 302 s
        XC second derivatives, pair terms: done in 755 s

    add(n) counts n more of the `total` units (`unit`: what they are, for the
    line) as done. Nothing is written before the loop has run for
    PROGRESS_AFTER seconds; then a line at once, one at every PROGRESS_STEP
    percent, and done() writes the last. All with Logger.info: nothing below
    that level, and nothing is then asked of the device.

    The kernels of a loop may still run when the loop goes on: where a line
    is due, the current stream is synchronized first, so that the time of
    the line is that of the work it counts. A loop that only queues its work
    (the drivers of the two-electron integrals) would write no line before
    done(), which waits for it: with sync=True add() waits for the work it
    counts, each time the count has grown by a twentieth of PROGRESS_STEP
    percent (at the level of Logger.info and above only).

    >>> prog = logger.Progress(mf, 'XC second derivatives, pair terms', ngrids)
    >>> for ao, mask, weight, coords in prog.blocks(ni.block_loop(mol, grids, nao, 2)):
    ...     ...

    Args:
        rec : a Logger, or an object with the attributes stdout and verbose
        label : what the loop computes
        total : the units of the whole loop (0: a step without a count, with
            `with Progress(rec, label, 0):` reported when it ends if it took
            PROGRESS_AFTER seconds)
    '''
    def __init__(self, rec, label, total, unit='grid', after=None, step=None,
                 sync=False):
        self.log = new_logger(rec, rec if isinstance(rec, lib.logger.Logger) else None)
        self.label = label
        self.total = total
        self.unit = unit
        self.sync = sync
        self.after = PROGRESS_AFTER if after is None else after
        self.step = PROGRESS_STEP if step is None else step
        self.count = 0
        self.printed = False
        self._synced = 0
        self._next = self.step
        self._lock = threading.Lock()   # the loops of several devices share one
        self._t0 = perf_counter()

    def _elapsed(self):
        cupy.cuda.get_current_stream().synchronize()
        return perf_counter() - self._t0

    def add(self, n=1):
        '''n more units are done'''
        with self._lock:
            self.count += n
            if self.log.verbose < INFO or self.total <= 0:
                return
            sync = self.sync and self.count - self._synced >= self.total * self.step / 2000.
            if sync:
                self._synced = self.count
        if sync:
            # not under the lock: the loops of the other devices go on
            cupy.cuda.get_current_stream().synchronize()
        with self._lock:
            if perf_counter() - self._t0 < self.after:
                return
            pct = 100. * self.count / self.total
            if pct < 100 and (pct >= self._next or not self.printed):
                dt = self._elapsed()
                self.log.info('    %s: %d%% of the %s after %d s', self.label, pct, self.unit, dt)
                self.printed = True
                self._next = (int(pct) // self.step + 1) * self.step

    def done(self, always=False):
        '''The loop has ended: the last line, if it wrote any (always: or if
        it ran for `after` seconds)'''
        if self.log.verbose < INFO:
            return
        with self._lock:
            if not (self.printed or always):
                return
            dt = self._elapsed()
            if self.printed or dt >= self.after:
                self.log.info('    %s: done in %d s', self.label, dt)
                self.printed = False

    # with Progress(log, label, 0): a step without a count
    def __enter__(self):
        self._t0 = perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.done(always=True)

    def blocks(self, block_loop):
        '''The items (ao, mask, weight, coords) of NumInt.block_loop, each
        counted with its grid points when the loop asks for the next one'''
        for blk in block_loop:
            n = blk[2].size
            yield blk
            blk = None
            self.add(n)
        self.done(always=True)

    def ranges(self, ranges):
        '''The pairs (p0, p1) of an iterable of ranges, each counted with its
        p1 - p0 units when the loop asks for the next one'''
        for p0, p1 in ranges:
            yield p0, p1
            self.add(p1 - p0)
        self.done(always=True)

    def items(self, iterable):
        '''The items of an iterable, each counted as one unit when the loop
        asks for the next one'''
        for x in iterable:
            yield x
            self.add(1)
        self.done(always=True)

info = lib.logger.info
note = lib.logger.note
warn = lib.logger.warn
debug = lib.logger.debug
debug1 = lib.logger.debug1
debug2 = lib.logger.debug2
timer_debug1 = _timer_debug1
timer_debug2 = _timer_debug2

class Logger(lib.logger.Logger):
    TIMER_LEVEL = TIMER_LEVEL

    def __init__(self, stdout=sys.stdout, verbose=NOTE):
        super().__init__(stdout=stdout, verbose=verbose)
    timer_debug1 = _timer_debug1
    timer_debug2 = _timer_debug2
    timer = timer
    init_timer = init_timer
    timer_silent = timer_silent
    print_mem_info = print_mem_info

def new_logger(rec=None, verbose=None):
    '''Create and return a :class:`Logger` object

    Args:
        rec : An object which carries the attributes stdout and verbose

        verbose : a Logger object, or integer or None
            The verbose level. If verbose is a Logger object, the Logger
            object is returned. If verbose is not specified (None),
            rec.verbose will be used in the new Logger object.
    '''
    if isinstance(verbose, Logger):
        log = verbose
    elif isinstance(verbose, int):
        if getattr(rec, 'stdout', None):
            log = Logger(rec.stdout, verbose)
        else:
            log = Logger(sys.stdout, verbose)
    else:
        log = Logger(rec.stdout, rec.verbose)
    return log
