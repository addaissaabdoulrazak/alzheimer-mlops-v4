def variations_hippocampiques(volume_t0: float, volume_t1: float) -> tuple[float, float]:
    """Retourne (delta en mm3, delta relatif en %) : T1-T0.
    Pour l'utiliser en régression, ne pas fournir les deux volumes de référence comme features.
    """
    if volume_t0 <= 0 or volume_t1 <= 0:
        raise ValueError("Les deux volumes doivent être strictement positifs")
    delta = float(volume_t1) - float(volume_t0)
    return delta, 100 * delta / float(volume_t0)
