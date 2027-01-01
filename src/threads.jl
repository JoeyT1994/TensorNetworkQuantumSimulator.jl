# Independent work runs on the Julia threads if there are several, BLAS uses only one and the tensors are on
# the CPU.
runs_on_threads(tn) = map_workers() > 1 && !haskey(task_local_storage(), :inside_independent_map) &&
    tensor_type(tn) === Tensor && !isempty(vertices(tn)) && !batched_device(device_reference(tn))

"""
    independent_map(f, tn, xs)

`[f(x) for x in xs]` for calls on the tensors of `tn` that do not depend on each other. They are divided
among the Julia threads, so `f` must not write to anything that they share.
"""
function independent_map(f, tn, xs)
    runs_on_threads(tn) && length(xs) > 1 || return with_kernel_workspace(() -> flush_subnormals(() -> map(f, xs)))
    # the calls must not use `threaded_map` themselves: they would share its scratch buffers
    return threaded_map(x -> task_local_storage(() -> flush_subnormals(() -> f(x)), :inside_independent_map, true), xs)
end

# Run `f()` with numbers below the normal range of their type set to zero. Environments of weakly entangled
# states are full of them, in single precision above all, and they slow matrix products down 30 times. The
# setting belongs to the thread, so the task has to stay on it. It does not reach the threads of BLAS.
function flush_subnormals(f)
    task = current_task()
    sticky, flushing = task.sticky, get_zero_subnormals()
    task.sticky = true
    set_zero_subnormals(true)
    try
        return f()
    finally
        set_zero_subnormals(flushing)
        task.sticky = sticky
    end
end

const SHARED_LOCK = ReentrantLock()

# `get!` for a dictionary that independent calls share. `f` runs outside the lock, so that the others
# need not wait for it, and two calls may both run it.
function shared_get!(f, dict, key)
    known = @lock SHARED_LOCK get(dict, key, nothing)
    isnothing(known) || return known
    value = f()
    return @lock SHARED_LOCK get!(dict, key, value)
end
