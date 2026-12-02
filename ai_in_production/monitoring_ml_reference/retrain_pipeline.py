def retrain_trigger(monitor, model, new_data_path):
    drift_report = monitor.check_drift()

    if drift_report and drift_report['alert']:
        print(f"Drift detected! Rate: {drift_report['drift']:.2f}")
        print("Triggering retraining...")

        # 1. Load fresh data
        import pandas as pd
        df = pd.read_csv(new_data_path)

        # 2. Retrain
        from sklearn.ensemble import RandomForestClassifier
        new_model = RandomForestClassifier(n_estimators=200)
        new_model.fit(df.drop('label', axis=1), df['label'])

        # 3. Evaluate before promoting
        from sklearn.model_selection import cross_val_score
        scores = cross_val_score(new_model, df.drop('label', axis=1),
                                 df['label'], cv=5)
        print(f"New model CV score: {scores.mean():.3f}")

        if scores.mean() > 0.80:  # promotion threshold
            import joblib
            joblib.dump(new_model, 'model_v2.pkl')
            print("Model promoted to production!")
        else:
            print("New model did not meet threshold. Keeping current model.")
