import networkx as nx
import numpy as np
import yaml
class NetworkGen:
    def __init__(self, config:str):
        with open(config,"r") as f:
            self.config = yaml.load(f, Loader=yaml.FullLoader)
        self.N = self.config["N"]
        self.k_avg = self.config["k_avg"]
        self.seed = self.config["seed"]
        if self.N<2:
            raise ValueError("N must be at least 2")
        if not 0<=self.k_avg<self.N-1:
            raise ValueError("k_avg must be between 0 and N-1")
        self.rng = np.random.default_rng(self.seed)
        self.p_edge = self.k_avg/(self.N - 1)
        self.G_A = None
        self.G_B = None

    def _generate_seed(self) -> int:
        return int(self.rng.integers(0, 2**32 -1))

    def generateErdosRenyiLayer(self) -> nx.Graph:
        G=nx.erdos_renyi_graph(n=self.N, p=self.p_edge, seed=self._generate_seed())
        return G

    def generateDuplexSystem(self):
        self.G_A = self.generateErdosRenyiLayer()
        self.G_B = self.generateErdosRenyiLayer()
        return self.G_A, self.G_B

    def degreeCorrelation(self)->float:
        if self.G_A is None or self.G_B is None:
            raise RuntimeError("Generate the duplex network first")
        degrees_A = np.array([self.G_A.degree(i) for i in range(self.N)])
        degrees_B = np.array([self.G_B.degree(i) for i in range(self.N)])

        if np.std(degrees_A) ==0 or np.std(degrees_B) ==0:
            return np.nan

        return float(np.corrcoef(degrees_A, degrees_B)[0,1])

    def getNetworkStats(self)->dict:
        if self.G_A is None or self.G_B is None:
            raise RuntimeError("Generate the duplex network first")

        def layer_stats(G: nx.Graph)->dict:
            degrees=np.array([degree for _, degree in G.degree()])
            return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "mean_degree": float(np.mean(degrees)),
                    "std_degree": int(np.std(degrees)), "min_degree": int(np.min(degrees)), "max_degree": int(np.max(degrees)),
                    "isolated_nodes": int(np.sum(degrees==0)), "connected": nx.is_connected(G)}
        return {"layer_A": layer_stats(self.G_A), "layer_B": layer_stats(self.G_B), "degree_correlation": self.degreeCorrelation()}

    def validateDuplex(self)->bool:
        if self.G_A is None or self.G_B is None:
            raise RuntimeError("Generate the duplex network first")
        expected_nodes=set(range(self.N))
        for G in(self.G_A, self.G_B):
            if set(G.nodes())!=expected_nodes:
                return False
            if nx.number_of_selfloops(G)>0:
                return False
        return True

