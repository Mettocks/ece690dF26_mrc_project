Day of demo programs to run

## `he_session.py`: client and server over the network

Two processes, real OpenFHE encryption (needs `_hemm`, see `src/HEMatMul/README.md`):

```sh
python demo/he_session.py server                 # listens on 127.0.0.1:50690
python demo/he_session.py client                 # in another terminal
```

Use `--host` / `--port` (or `HE_HOST` / `HE_PORT`) to change the address, for example `server --host 0.0.0.0` and `client --host <server ip>` across machines. The client encrypts three toy layers, the server multiplies them by its weights, and the client checks each decrypted result against NumPy. `--secure` uses N = 16384 with 128-bit security.
