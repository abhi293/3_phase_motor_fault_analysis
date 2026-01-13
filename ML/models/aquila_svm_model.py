"""
Aquila Optimization Algorithm + SVM model implementation.

Reference: Abualigah, L., et al. (2021). 
"Aquila Optimizer: A novel meta-heuristic optimization algorithm."
Computers & Industrial Engineering, 157, 107250.
"""
import numpy as np
import math
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score


class AquilaOptimizer:
    """
    Aquila Optimizer for hyperparameter optimization.
    
    The Aquila Optimizer mimics the hunting behavior of Aquila (golden eagles).
    """
    
    def __init__(self, n_iterations=30, n_agents=20, lb=None, ub=None):
        """
        Initialize Aquila Optimizer.
        
        Args:
            n_iterations: Number of iterations
            n_agents: Number of search agents (population size)
            lb: Lower bounds for parameters
            ub: Upper bounds for parameters
        """
        self.n_iterations = n_iterations
        self.n_agents = n_agents
        self.lb = np.array(lb) if lb is not None else None
        self.ub = np.array(ub) if ub is not None else None
        self.best_position = None
        self.best_fitness = float('-inf')
        self.convergence_curve = []
        
    def optimize(self, objective_function, n_dimensions):
        """
        Run Aquila optimization algorithm.
        
        Args:
            objective_function: Function to maximize (fitness function)
            n_dimensions: Number of parameters to optimize
            
        Returns:
            best_position, best_fitness, convergence_curve
        """
        # Initialize population randomly
        positions = np.random.uniform(
            self.lb, self.ub, 
            size=(self.n_agents, n_dimensions)
        )
        
        # Evaluate initial population
        fitness = np.array([objective_function(pos) for pos in positions])
        
        # Initialize best solution
        best_idx = np.argmax(fitness)
        self.best_position = positions[best_idx].copy()
        self.best_fitness = fitness[best_idx]
        self.convergence_curve.append(self.best_fitness)
        
        # Main optimization loop
        for iteration in range(self.n_iterations):
            t = iteration / self.n_iterations  # Normalized time [0, 1]
            
            # Calculate mean position
            mean_position = np.mean(positions, axis=0)
            
            for i in range(self.n_agents):
                # Aquila has 4 hunting methods
                
                # Method 1: Expanded exploration (High soar with vertical stoop)
                if t <= 0.66:
                    if np.random.random() < 0.5:
                        # Eq. (3) in paper
                        r1 = np.random.random()
                        positions[i] = self.best_position * (1 - t) + \
                                     (mean_position - self.best_position * r1)
                    else:
                        # Eq. (4) in paper - with Levy flight
                        r2 = np.random.random()
                        levy = self._levy_flight(n_dimensions)
                        positions[i] = self.best_position * levy + \
                                     positions[np.random.randint(self.n_agents)] + \
                                     (mean_position - positions[i]) * r2
                
                # Method 2: Narrowed exploration (Contour flight with short glide attack)
                elif t <= 0.83:
                    # Eq. (6) in paper
                    r3 = np.random.random()
                    r4 = np.random.random()
                    dim_to_select = int(n_dimensions * r3)
                    positions[i] = self.best_position * self._levy_flight(n_dimensions) + \
                                 positions[np.random.randint(self.n_agents)] + \
                                 (mean_position - positions[i]) * r4
                
                # Method 3: Expanded exploitation (Low flight with slow descent attack)
                elif t <= 0.94:
                    # Eq. (9) in paper
                    alpha = 0.1
                    delta = 0.1
                    G1 = 2 * np.random.random() - 1
                    G2 = 2 * (1 - t)
                    positions[i] = (self.best_position - mean_position) * alpha - \
                                 np.random.random() + \
                                 ((self.ub - self.lb) * np.random.random() + self.lb) * delta
                
                # Method 4: Narrowed exploitation (Walk and grab prey)
                else:
                    # Eq. (11) in paper
                    G1 = 2 * np.random.random() - 1
                    G2 = 2 * (1 - t)
                    QF = t ** ((2 * np.random.random() - 1))
                    positions[i] = QF * self.best_position - \
                                 (G1 * positions[i] * np.random.random()) - \
                                 G2 * self._levy_flight(n_dimensions) + \
                                 np.random.random() * G1
                
                # Boundary checking
                positions[i] = np.clip(positions[i], self.lb, self.ub)
            
            # Evaluate new positions
            fitness = np.array([objective_function(pos) for pos in positions])
            
            # Update best solution
            best_idx = np.argmax(fitness)
            if fitness[best_idx] > self.best_fitness:
                self.best_fitness = fitness[best_idx]
                self.best_position = positions[best_idx].copy()
            
            self.convergence_curve.append(self.best_fitness)
            
            if (iteration + 1) % 5 == 0:
                print(f"  Iteration {iteration + 1}/{self.n_iterations}, Best Fitness: {self.best_fitness:.6f}")
        
        return self.best_position, self.best_fitness, self.convergence_curve
    
    def _levy_flight(self, n):
        """
        Generate Levy flight random walk.
        
        Levy flight is a random walk where step lengths have a Levy distribution.
        """
        beta = 1.5
        sigma = (math.gamma(1 + beta) * np.sin(np.pi * beta / 2) / 
                (math.gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)))**(1 / beta)
        u = np.random.randn(n) * sigma
        v = np.random.randn(n)
        step = u / np.abs(v)**(1 / beta)
        return 0.01 * step


class AquilaSVMModel:
    """
    SVM with Aquila Optimizer for hyperparameter tuning.
    """
    
    def __init__(self, n_iterations=30, n_agents=20, kernel='rbf', random_state=42):
        """
        Initialize Aquila+SVM model.
        
        Args:
            n_iterations: Number of Aquila optimization iterations
            n_agents: Number of Aquila search agents
            kernel: SVM kernel type
            random_state: Random seed
        """
        self.n_iterations = n_iterations
        self.n_agents = n_agents
        self.kernel = kernel
        self.random_state = random_state
        self.best_params = None
        self.model = None
        self.convergence_curve = None
        
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=1):
        """
        Train SVM with Aquila optimization for hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            verbose: Verbosity level
            
        Returns:
            Training history with convergence curve
        """
        if verbose:
            print(f"Training Aquila+SVM with {self.kernel} kernel...")
            print(f"Aquila Optimizer: {self.n_iterations} iterations, {self.n_agents} agents")
        
        # Define parameter bounds for SVM
        if self.kernel == 'rbf':
            # Optimize C and gamma for RBF kernel
            lb = np.array([0.1, 0.0001])  # [C_min, gamma_min]
            ub = np.array([100.0, 10.0])   # [C_max, gamma_max]
            param_names = ['C', 'gamma']
        elif self.kernel == 'linear':
            # Optimize only C for linear kernel
            lb = np.array([0.1])
            ub = np.array([100.0])
            param_names = ['C']
        else:
            # For other kernels, optimize C and gamma
            lb = np.array([0.1, 0.0001])
            ub = np.array([100.0, 10.0])
            param_names = ['C', 'gamma']
        
        # Initialize Aquila optimizer
        aquila = AquilaOptimizer(
            n_iterations=self.n_iterations,
            n_agents=self.n_agents,
            lb=lb,
            ub=ub
        )
        
        # Define objective function (fitness function)
        def objective(params):
            try:
                if self.kernel == 'linear':
                    C = params[0]
                    svm = SVC(C=C, kernel='linear', random_state=self.random_state)
                elif self.kernel == 'rbf':
                    C, gamma = params
                    svm = SVC(C=C, gamma=gamma, kernel='rbf', random_state=self.random_state)
                else:
                    C, gamma = params
                    svm = SVC(C=C, gamma=gamma, kernel=self.kernel, random_state=self.random_state)
                
                # Use 3-fold cross-validation for fitness evaluation
                scores = cross_val_score(svm, X_train, y_train, cv=3, scoring='accuracy', n_jobs=-1)
                return scores.mean()
            except:
                return 0.0  # Return low fitness if parameters cause error
        
        # Run Aquila optimization
        if verbose:
            print("Running Aquila optimization...")
        
        best_params, best_fitness, convergence_curve = aquila.optimize(
            objective, 
            n_dimensions=len(lb)
        )
        
        self.convergence_curve = convergence_curve
        
        # Store best parameters
        if self.kernel == 'linear':
            self.best_params = {'C': best_params[0]}
        else:
            self.best_params = {'C': best_params[0], 'gamma': best_params[1]}
        
        if verbose:
            print(f"\nOptimization completed!")
            print(f"Best parameters: {self.best_params}")
            print(f"Best CV accuracy: {best_fitness:.6f}")
        
        # Train final model with optimized parameters
        if self.kernel == 'linear':
            self.model = SVC(
                C=self.best_params['C'],
                kernel='linear',
                random_state=self.random_state,
                probability=True
            )
        else:
            self.model = SVC(
                C=self.best_params['C'],
                gamma=self.best_params['gamma'],
                kernel=self.kernel,
                random_state=self.random_state,
                probability=True
            )
        
        self.model.fit(X_train, y_train)
        
        if verbose:
            train_score = self.model.score(X_train, y_train)
            print(f"Training accuracy: {train_score:.4f}")
            if X_val is not None:
                val_score = self.model.score(X_val, y_val)
                print(f"Validation accuracy: {val_score:.4f}")
            print(f"Number of support vectors: {self.model.n_support_}")
        
        # Return history with convergence curve
        history = {
            'loss': [1 - acc for acc in convergence_curve],  # Convert accuracy to loss
            'accuracy': convergence_curve,
            'best_params': self.best_params
        }
        
        return history
    
    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        return self.model.predict_proba(X)
    
    def save(self, filepath):
        """Save model to file."""
        model_data = {
            'model': self.model,
            'best_params': self.best_params,
            'convergence_curve': self.convergence_curve
        }
        joblib.dump(model_data, filepath)
    
    def load(self, filepath):
        """Load model from file."""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.best_params = model_data['best_params']
        self.convergence_curve = model_data['convergence_curve']
