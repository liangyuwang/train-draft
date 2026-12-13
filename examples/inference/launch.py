"""Build the configured inference replicas and expose one routed service on rank zero."""
import argparse
from contextlib import ExitStack, contextmanager
import json
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
import secrets

from examples.model.nanogpt import NanoGPTConfig
from examples.model.nanogpt.checkpoint import read_checkpoint
from examples.parallel import ParallelConfig, load_role_config
from tierweave.inference import InferenceEngine, InferenceRouter, InferenceServing, ServingClient, WeightSource
from tierweave.inference import run_serving_worker, serve_connection

from .parallel import replica_adapter, replica_target, replica_width, validate_inference_parallel


def parse_runtime(parser, argv):
    parser.add_argument("--config", type=Path, help="Inference settings or a file with an inference section")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--num-pages", type=int, default=64)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--prefill-chunk-size", type=int, default=32)
    parser.add_argument("--tokenizer", choices=("gpt2", "character"), default="gpt2")
    parser.add_argument("--meta", type=Path)
    first = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    first.add_argument("--config", type=Path)
    config_path = first.parse_known_args(argv)[0].config
    settings = load_role_config(config_path, "inference") if config_path is not None else {}
    parallel = ParallelConfig.from_dict(settings.pop("parallel", {}))
    integers = ("threads", "num_pages", "page_size", "max_batch_size", "prefill_chunk_size")
    choices = {"device": ("cpu", "cuda"), "dtype": ("float32", "float16", "bfloat16")}
    unknown = settings.keys() - {*integers, *choices}
    if unknown:
        parser.error(f"unknown inference settings: {sorted(unknown)}")
    for name, value in settings.items():
        if ((name in integers and (type(value) is not int or value < 1))
                or (name in choices and value not in choices[name])):
            parser.error(f"invalid inference.{name}: {value!r}")
    parser.set_defaults(**settings)
    args = parser.parse_args(argv)
    if any(getattr(args, name) < 1 for name in integers):
        parser.error("thread, page, batch and prefill sizes must be positive")
    args.parallel = parallel
    return args


@contextmanager
def _routed_service(local, rank, replicas, store, listener):
    """Authenticate each replica leader through the launcher rendezvous."""
    if replicas == 1:
        yield local
        return
    if rank != 0:
        host, port, key = json.loads(store.get("router").decode())
        with Client((host, port), authkey=bytes.fromhex(key)) as connection:
            connection.send_bytes(str(rank).encode())
            serve_connection(local, connection)
        yield None
        return

    with ExitStack() as stack:
        endpoints = {rank: local}
        for _ in range(replicas - 1):
            connection = stack.enter_context(listener.accept())
            leader = int(connection.recv_bytes(32))
            if leader in endpoints:
                raise ValueError("Duplicate serving replica leader")
            endpoints[leader] = stack.enter_context(ServingClient(connection))
        router = stack.enter_context(InferenceRouter([endpoints[r] for r in sorted(endpoints)]))
        yield router


def _agree(world, phase, prepare, describe=lambda result: None):
    """Finish local startup work and report failures before entering the next collective."""
    if world == 1:
        return prepare()
    import torch.distributed as dist
    try:
        result = prepare()
        report = ("ok", describe(result))
    except SystemExit as exc:
        report = ("exit", exc.code)
    except Exception as exc:
        report = ("error", f"{type(exc).__name__}: {exc}")
    reports = [None] * world
    dist.all_gather_object(reports, report)
    if all(item == ("exit", 0) for item in reports):
        raise SystemExit(0)
    errors = [f"rank {rank}: {value}" for rank, (status, value) in enumerate(reports) if status != "ok"]
    if errors:
        raise ValueError(f"Inference {phase} failed on " + ", ".join(errors))
    if any(item != reports[0] for item in reports):
        raise ValueError(f"Inference {phase} settings differ across ranks")
    return result


def _inputs(args, world, load_tokenizer):
    import torch

    torch.set_num_threads(args.threads)
    config = NanoGPTConfig.from_json(args.model_config) if args.model_config else None
    config, values = read_checkpoint(args.checkpoint, model_config=config)
    validate_inference_parallel(args.parallel, config)
    if world != args.parallel.dp * replica_width(args.parallel):
        raise ValueError("torchrun WORLD_SIZE must equal dp * replica width")
    tokenizer = load_tokenizer(args.tokenizer, args.meta)
    size = tokenizer.n_vocab
    if not 1 <= size <= config.vocab_size:
        raise ValueError("Tokenizer/output vocabulary must fit the model vocabulary")
    # A vocabulary prefix has exactly these input/output rows. The checkpoint remains untouched.
    if size < config.vocab_size:
        for name in ("embedding.token.weight", "head.projection.weight"):
            if name in values:
                values[name] = values[name][:size]
    device = torch.device(args.device)
    if world > 1 and device.type == "cuda":
        from tierweave.runtime import prepare_nccl_environment
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        prepare_nccl_environment()
    return config, values, tokenizer, device


def _listener(stack, rank, replicas, store):
    if rank == 0 and replicas > 1:
        host, key = os.environ["MASTER_ADDR"], secrets.token_bytes(32)
        listener = stack.enter_context(Listener((host, 0), authkey=key, backlog=replicas))
        store.set("router", json.dumps((host, listener.address[1], key.hex())))
        return listener


@contextmanager
def open_service(parser, argv, load_tokenizer):
    """On rank zero yield the service/tokenizer. Other ranks drive their local workers."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    with ExitStack() as stack:
        rank, store, handle = 0, None, None
        if world > 1:
            import torch.distributed as dist

            store, rank, _ = next(dist.rendezvous("env://"))
            store = dist.PrefixStore("example-inference", store)
            # Startup agreement precedes device selection and model-group creation.
            dist.init_process_group("gloo", store=store, rank=rank, world_size=world)
            stack.callback(dist.destroy_process_group)
        args = _agree(world, "configuration", lambda: parse_runtime(parser, argv),
                      lambda a: {k: v for k, v in vars(a).items() if k not in {"config", "model_config", "checkpoint", "meta"}})
        import torch
        config, values, tokenizer, device = _agree(world, "inputs", lambda: _inputs(args, world, load_tokenizer),
                                                   lambda data: (data[0], data[2].n_vocab))
        width = replica_width(args.parallel)
        if width > 1:
            for leader in range(0, world, width):
                backend = "nccl" if device.type == "cuda" else "gloo"
                subgroup = dist.new_group(list(range(leader, leader + width)), backend=backend)
                if leader <= rank < leader + width:
                    handle = subgroup
        start = rank // width * width
        ranks = tuple(range(start, start + width))

        def bind_model():
            adapter = replica_adapter(config, args.parallel, ranks=ranks, process_group=handle,
                                      dtype=getattr(torch, args.dtype), output_vocab_size=tokenizer.n_vocab)
            layout = None
            if args.parallel.pp > 1 and config.tie_weights and "head.projection.weight" in adapter.parameters:
                layout = replica_target(adapter, config, device=device, target_participant=rank).layout
            return adapter, layout, WeightSource.from_full(values)

        adapter, layout, source = _agree(world, "model binding", bind_model)
        del values
        engine = _agree(world, "engine setup", lambda: stack.enter_context(InferenceEngine(
            adapter, weight_values=source, target_layout=layout, device=device, num_pages=args.num_pages,
            page_size=args.page_size, max_batch_size=args.max_batch_size)))
        del source
        listener = _agree(world, "router setup", lambda: _listener(stack, rank, args.parallel.dp, store))
        control = dist.PrefixStore(f"replica-{start}", store) if width > 1 else None
        if rank != start:
            run_serving_worker(engine, control_store=control)
            yield args, None, tokenizer
            return
        local = stack.enter_context(InferenceServing(engine, prefill_chunk_size=args.prefill_chunk_size,
                                                    control_store=control))
        with _routed_service(local, rank, args.parallel.dp, store, listener) as service:
            yield args, service, tokenizer
