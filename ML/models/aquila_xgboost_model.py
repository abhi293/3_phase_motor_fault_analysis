"""
Aquila Optimization Algorithm + XGBoost model implementation.

Reference: Abualigah, L., et al. (2021). 
"Aquila Optimizer: A novel meta-heuristic optimization algorithm."
Computers & Industrial Engineering, 157, 107250.
"""
import numpy as np
import math
import joblib
from sklearn.model_selection import cross_val_score

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not installed. Install with: pip install xgboost")


class AquilaOptimizer:
    """
    Aquila Optimizer for hyperparameter optimization.
    """
    
    def __init__(self, n_iterations=30, n_agents=20, lb=None, ub=None):
        """
        Initialize Aquila Optimizer.
        
        Args:
            n_iterations: Number of iterations
            n_agents: Number of search agents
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
            objective_function: Function to maximize
            n_dimensions: Number of parameters
            
        Returns:
            best_position, best_fitness, convergence_curve
        """
        # Initialize population
        positions = np.random.uniform(
            self.lb, self.ub, 
            size=(self.n_agents, n_dimensions)
        )
        
        # Evaluate initial population
        fitness = np.array([objective_function(pos) for pos in positions])
        
        # Initialize best
        best_idx = np.argmax(fitness)
        self.best_position = positions[best_idx].copy()
        self.best_fitness = fitness[best_idx]
        self.convergence_curve.append(self.best_fitness)
        
        # Main loop
        for iteration in range(self.n_iterations):
            t = iteration / self.n_iterations
            mean_position = np.mean(positions, axis=0)
            
            for i in range(self.n_agents):
                # Four hunting strategies of Aquila
                
                if t <= 0.66:
                    if np.random.random() < 0.5:
                        r1 = np.random.random()
                        positions[i] = self.best_position * (1 - t) + \
                                     (mean_position - self.best_position * r1)
                    else:
                        r2 = np.random.random()
                        levy = self._levy_flight(n_dimensions)
                        positions[i] = self.best_position * levy + \
                                     positions[np.random.randint(self.n_agents)] + \
                                     (mean_position - positions[i]) * r2
                
                elif t <= 0.83:
                    r3 = np.random.random()
                    r4 = np.random.random()
                    positions[i] = self.best_position * self._levy_flight(n_dimensions) + \
                                 positions[np.random.randint(self.n_agents)] + \
                                 (mean_position - positions[i]) * r4
                
                elif t <= 0.94:
                    alpha = 0.1
                    delta = 0.1
                    positions[i] = (self.best_position - mean_position) * alpha - \
                                 np.random.random() + \
                                 ((self.ub - self.lb) * np.random.random() + self.lb) * delta
                
                else:
                    G1 = 2 * np.random.random() - 1
                    G2 = 2 * (1 - t)
                    QF = t ** ((2 * np.random.random() - 1))
                    positions[i] = QF * self.best_position - \
                                 (G1 * positions[i] * np.random.random()) - \
                                 G2 * self._levy_flight(n_dimensions) + \
                                 np.random.random() * G1
                
                positions[i] = np.clip(positions[i], self.lb, self.ub)
            
            # Evaluate
            fitness = np.array([objective_function(pos) for pos in positions])
            
            # Update best
            best_idx = np.argmax(fitness)
            if fitness[best_idx] > self.best_fitness:
                self.best_fitness = fitness[best_idx]
                self.best_position = positions[best_idx].copy()
            
            self.convergence_curve.append(self.best_fitness)
            
            if (iteration + 1) % 5 == 0:
                print(f"  Iteration {iteration + 1}/{self.n_iterations}, Best Fitness: {self.best_fitness:.6f}")
        
        return self.best_position, self.best_fitness, self.convergence_curve
    
    def _levy_flight(self, n):
        """Generate Levy flight random walk."""
        beta = 1.5
        sigma = (math.gamma(1 + beta) * np.sin(np.pi * beta / 2) / 
                (math.gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)))**(1 / beta)
        u = np.random.randn(n) * sigma
        v = np.random.randn(n)
        step = u / np.abs(v)**(1 / beta)
        return 0.01 * step


class AquilaXGBoostModel:
    """
    XGBoost with Aquila Optimizer for hyperparameter tuning.
    """
    
    def __init__(self, n_iterations=30, n_agents=20, random_state=42):
        """
        Initialize Aquila+XGBoost model.
        
        Args:
            n_iterations: Number of Aquila optimization iterations
            n_agents: Number of Aquila search agents
            random_state: Random seed
        """
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is required. Install with: pip install xgboost")
        
        self.n_iterations = n_iterations
        self.n_agents = n_agents
        self.random_state = random_state
        self.best_params = None
        self.model = None
        self.convergence_curve = None
        
    def train(self, X_train, y_train, X_val=None, y_val=None, verbose=1):
        """
        Train XGBoost with Aquila optimization for hyperparameter tuning.
        
        Optimizes: learning_rate, max_depth, n_estimators, subsample, colsample_bytree
        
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
            print(f"Training Aquila+XGBoost...")
            print(f"Aquila Optimizer: {self.n_iterations} iterations, {self.n_agents} agents")
        
        # Define parameter bounds for XGBoost
        # [learning_rate, max_depth, n_estimators, subsample, colsample_bytree]
        lb = np.array([0.01, 3, 50, 0.5, 0.5])
        ub = np.array([0.3, 10, 300, 1.0, 1.0])
        
        # Initialize Aquila optimizer
        aquila = AquilaOptimizer(
            n_iterations=self.n_iterations,
            n_agents=self.n_agents,
            lb=lb,
            ub=ub
        )
        
        # Define objective function
        def objective(params):
            try:
                learning_rate = params[0]
                max_depth = int(params[1])
                n_estimators = int(params[2])
                subsample = params[3]
                colsample_bytree = params[4]
                
                xgb = XGBClassifier(
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    n_estimators=n_estimators,
                    subsample=subsample,
                    colsample_bytree=colsample_bytree,
                    random_state=self.random_state,
                    verbosity=0,
                    use_label_encoder=False,
                    eval_metric='logloss'
                )
                
                # Use 3-fold cross-validation
                scores = cross_val_score(xgb, X_train, y_train, cv=3, scoring='accuracy', n_jobs=-1)
                return scores.mean()
            except:
                return 0.0
        
        # Run optimization
        if verbose:
            print("Running Aquila optimization...")
        
        best_params, best_fitness, convergence_curve = aquila.optimize(
            objective, 
            n_dimensions=5
        )
        
        self.convergence_curve = convergence_curve
        
        # Store best parameters
        self.best_params = {
            'learning_rate': best_params[0],
            'max_depth': int(best_params[1]),
            'n_estimators': int(best_params[2]),
            'subsample': best_params[3],
            'colsample_bytree': best_params[4]
        }
        
        if verbose:
            print(f"\nOptimization completed!")
            print(f"Best parameters:")
            for key, val in self.best_params.items():
                print(f"  {key}: {val}")
            print(f"Best CV accuracy: {best_fitness:.6f}")
        
        # Train final model with optimized parameters
        self.model = XGBClassifier(
            learning_rate=self.best_params['learning_rate'],
            max_depth=self.best_params['max_depth'],
            n_estimators=self.best_params['n_estimators'],
            subsample=self.best_params['subsample'],
            colsample_bytree=self.best_params['colsample_bytree'],
            random_state=self.random_state,
            verbosity=0,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        
        self.model.fit(X_train, y_train)
        
        if verbose:
            train_score = self.model.score(X_train, y_train)
            print(f"Training accuracy: {train_score:.4f}")
            if X_val is not None:
                val_score = self.model.score(X_val, y_val)
                print(f"Validation accuracy: {val_score:.4f}")
            
            # Feature importance
            if hasattr(self.model, 'feature_importances_'):
                print(f"Feature importances: {self.model.feature_importances_}")
        
        # Return history
        history = {
            'loss': [1 - acc for acc in convergence_curve],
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
