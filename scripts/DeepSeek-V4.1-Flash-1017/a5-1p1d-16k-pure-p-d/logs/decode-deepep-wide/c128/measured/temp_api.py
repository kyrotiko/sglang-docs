from ais_bench.benchmark.models import VLLMCustomAPIChatStream

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr='vllm-api-stream-chat',
        path="/mnt/share/weight/DeepSeek-V4.1-Flash-1017",
        model="dsv4",
        api_key="",
        request_rate=0,
        retry=1,
        stream=True,
        host_ip="192.168.6.13",
        host_port=30002,
        url="",
        max_out_len=1025,
        batch_size=128,
        generation_kwargs=dict(
            temperature=0,
            ignore_eos=True,
            bootstrap_host="2.2.2.2",
            bootstrap_room=0,
        )
    )
]
