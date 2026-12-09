"""Polynomial regression with optional gradient-based genome optimization."""
import argparse
import math
import random
from typing import List, Callable

import numpy as np
from matplotlib import pyplot as plt
from neat import NeatViewer, Population, Genome, TorchOptimizationConfig
import sympy as sp


class NeatUniversalFuncViewer(NeatViewer):
    def __init__(self, population: Population, target_function: Callable[[float], float], complexity_penalty: float = 0.0, target_function_str: str|None = None):
        super().__init__(population, ["$x$", "$x^2$"], ["$f(x)$"])
        self.target_function = target_function
        self.target_function_str = target_function_str
        self.dataset: List[float] = sorted(random.random() * 10.0 for _ in range(100))
        self.training_data = ([self.make_inputs(x) for x in self.dataset],
                              [[self.make_output(x)] for x in self.dataset])
        self.complexity_penalty = complexity_penalty

    def make_output(self, x: float):
        return self.target_function(x) #-0.1*x**3 - x**2 + 3*x

    def make_inputs(self, x: float):
        return [x, x*x]

    def show_game(self):
        self.game_ax.clear()
        self.game_ax.scatter(self.dataset, [self.make_output(x) for x in self.dataset], label="Target")
        validation_x = np.linspace(self.dataset[0] - (self.dataset[-1] - self.dataset[0]) * 0.25, self.dataset[-1] + (self.dataset[-1] - self.dataset[0]) * 0.25, 200)
        validation_y = [self.population.current_best_genome.activate_network(self.make_inputs(x))[0] for x in validation_x]
        self.game_ax.plot(validation_x, validation_y, label="Prediction")
        self.game_ax.set_title(f"Approximation of ${sp.latex(self.target_function_str)}$")
        self.game_ax.legend()

    def game_loop(self):
        best_ever = self.population.current_best_genome
        for best_ever in self.population.run(self.evaluate_fitness, training_data=self.training_data):
            self.fitness_history.append(best_ever.fitness)
            self.show_brain(best_ever)
            self.show_game()
            self.show_error()
            print(f"Generation {self.population.current_generation:02d}: {best_ever.summarize()}")
            formula = best_ever.get_symbolic_formula(["x", "x**2"], precision=2)
            print(formula)
            formula_short = formula.xreplace({n: round(n, 2) for n in formula.atoms(sp.Float)})
            max_length = 100
            if len(str(formula_short)) > max_length:
                self.brain_ax.set_title("Best network:\n(see formula in console)")
            else:
                latex = sp.latex(formula_short)
                self.brain_ax.set_title("Best network:\n$" + latex + "$")
            plt.pause(0.01)

    def evaluate_fitness(self, genome: Genome, network_size_loss: float = 1.0) -> float:
        # Preserve the original SUM of squared errors (PyTorch minimizes the mean).
        error = 0.0
        try:
            for x in self.dataset:
                prediction = genome.activate_network(self.make_inputs(x))[0]
                if not math.isfinite(prediction):
                    return -math.inf
                delta = prediction - self.make_output(x)
                error += delta * delta
        except (OverflowError, ValueError):
            return -math.inf
        hidden = sum(n.kind == "hidden" for n in genome.nodes.values())
        return -error - self.complexity_penalty * hidden


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer", default="SGD", choices=["none", "Adam", "AdamW", "SGD", "RMSprop", "Adagrad", "LBFGS", "Adadelta", "Adamax", "Rprop"])
    parser.add_argument("--steps", type=int, default=20, help="Outer optimizer steps per genome")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--every", type=int, default=5, help="Optimize every N generations, starting with generation 1")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--symbolic", action="store_true", help="Enable sum/product, linear activation, neutral splits and flexible DAG connections")
    parser.add_argument("--complexity-penalty", type=float, default=0.1, help="Fitness penalty per hidden node")
    parser.add_argument("--headless", action="store_true", help="Run without interactive plots")
    parser.add_argument("--formula", type=str, default="-cos(x^2) + 0.2 * x", help="The formula we want to approximate.")
    args = parser.parse_args()
    random.seed(args.seed)
    config = None
    if args.optimizer != "none":
        kwargs = {"max_iter": 5, "line_search_fn": "strong_wolfe"} if args.optimizer == "LBFGS" else {}
        lr = args.lr if args.lr is not None else (0.5 if args.optimizer == "LBFGS" else 0.01)
        config = TorchOptimizationConfig(optimizer=args.optimizer, steps=args.steps,
                                         learning_rate=lr, every_n_generations=args.every,
                                         optimizer_kwargs=kwargs, device=args.device)
    population = Population(
        population_size=args.population,
        generations=args.generations,
        elite_fraction=0.15,
        weight_mutation_rate=1.0 if config is None else 0.1,
        add_connection_rate=0.2,
        add_node_rate=0.3,
        remove_connection_rate=0.02,
        remove_node_rate=0.3,
        activation_function_rate=0.1,
        max_weight_perturb=0.1,
        torch_optimization=config,
        aggregation_kinds=("sum", "product") if args.symbolic else ("sum",),
        activation_choices=("linear", "cos", "sqrt"), #None, # ("linear",) if args.symbolic else None,
        aggregation_function_rate=0.05 if args.symbolic else 0.0,
        neutral_node_splits=args.symbolic,
        flexible_connections=args.symbolic,
    ).init(2, 1)

    target_formula = args.formula
    expr = sp.sympify(target_formula)
    x = sp.Symbol("x")
    func = sp.lambdify(x, expr, modules="numpy")

    viewer = NeatUniversalFuncViewer(population, func, args.complexity_penalty, target_function_str=str(expr))
    if args.headless:
        for best in population.run(viewer.evaluate_fitness, training_data=viewer.training_data):
            print(f"Generation {population.current_generation:02d}: {best.summarize()}")
        print(population.current_best_genome.get_symbolic_formula(["x", "x**2"]))
        plt.close("all")
    else:
        viewer.start()


if __name__ == "__main__":
    main()
