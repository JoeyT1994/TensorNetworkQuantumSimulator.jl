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
    # A callback may yield to another task on the same thread. Leave the thread's
    # floating-point mode alone, including when a local norm is subnormal.
    length(xs) > 1 && runs_on_threads(tn) || return with_kernel_workspace(() -> map(f, xs))
    # the calls must not use `threaded_map` themselves: they would share its scratch buffers
    return threaded_map(x -> task_local_storage(() -> f(x), :inside_independent_map, true), xs)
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
